"""Vector-store adapters for ggbot local RAG."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ggbot.research.papers import without_legacy_paper_fields
from ggbot.research.rag.local import LocalChunk


@dataclass
class VectorSearchHit:
    """A dense vector hit returned by an external vector store."""

    chunk_id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ChromaVectorIndex:
    """ChromaDB-backed vector index for ggbot RAG chunks."""

    def __init__(
        self,
        workspace: Path,
        *,
        persist_path: str | Path | None = None,
        collection_prefix: str = "ggbot_rag",
    ) -> None:
        self.workspace = workspace
        self.persist_path = Path(persist_path).expanduser() if persist_path else (
            workspace / "research" / "rag" / "chroma"
        )
        if not self.persist_path.is_absolute():
            self.persist_path = (workspace / self.persist_path).resolve()
        self.collection_prefix = collection_prefix
        self._client: Any = None
        self._import_error: str = ""

    @property
    def provider(self) -> str:
        return "chroma"

    @property
    def available(self) -> bool:
        try:
            self._ensure_client()
            return True
        except Exception as exc:
            self._import_error = str(exc)
            return False

    @property
    def status(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "available": self.available,
            "path": str(self.persist_path),
            "error": self._import_error,
        }

    def health_check(
        self,
        chunks: list[LocalChunk],
        *,
        collection: str | None = None,
        _retry_stale_client: bool = True,
    ) -> dict[str, Any]:
        """Probe persisted collections with a real vector query.

        Client construction and embedding coverage do not read the HNSW segment.
        This check compares Chroma counts with local chunks and executes one ANN
        query per logical collection so damaged segment files are surfaced.
        """
        try:
            client = self._ensure_client()
        except Exception as exc:
            return {
                "healthy": False,
                "probe_performed": False,
                "provider": self.provider,
                "path": str(self.persist_path),
                "error": f"{type(exc).__name__}: {exc}",
                "collections": [],
                "redundant_collections": [],
            }

        scoped_chunks = [
            chunk
            for chunk in chunks
            if collection is None or chunk.collection == collection
        ]
        missing_embeddings = [chunk.chunk_id for chunk in scoped_chunks if not chunk.embedding]
        grouped = self._group_chunks(chunks, collection=collection)
        reports: list[dict[str, Any]] = []
        used_physical_names: set[str] = set()
        for logical_name, expected_chunks in sorted(grouped.items()):
            report: dict[str, Any] = {
                "collection": logical_name,
                "expected_count": len(expected_chunks),
                "actual_count": 0,
                "query_ok": False,
                "healthy": False,
            }
            try:
                physical, legacy = self._get_collection_for_logical(client, logical_name)
                report["physical_name"] = physical.name
                report["legacy_name"] = legacy
                used_physical_names.add(physical.name)
                actual_count = int(physical.count())
                report["actual_count"] = actual_count
                if actual_count != len(expected_chunks):
                    raise RuntimeError(
                        f"vector count mismatch: expected {len(expected_chunks)}, got {actual_count}"
                    )
                if expected_chunks:
                    result = physical.query(
                        query_embeddings=[expected_chunks[0].embedding],
                        n_results=1,
                        include=["metadatas", "distances"],
                    )
                    if not (result.get("ids") or [[]])[0]:
                        raise RuntimeError("probe query returned no vector id")
                report["query_ok"] = True
                report["healthy"] = True
            except Exception as exc:
                if not expected_chunks and self._is_missing_collection_error(exc):
                    report["query_ok"] = True
                    report["healthy"] = True
                else:
                    report["error"] = f"{type(exc).__name__}: {exc}"
            reports.append(report)

        try:
            listed_names = {
                self._collection_item_name(item)
                for item in self._list_collections(client)
            }
            all_managed_names = {
                name
                for name in listed_names
                if name.startswith(f"{self.collection_prefix}_")
            }
            all_stage_names = {
                name for name in listed_names if name.startswith("ggbot_stage_")
            }
        except Exception as exc:
            return {
                "healthy": False,
                "probe_performed": True,
                "provider": self.provider,
                "path": str(self.persist_path),
                "error": f"failed to list Chroma collections: {type(exc).__name__}: {exc}",
                "collections": reports,
                "missing_embedding_count": len(missing_embeddings),
                "missing_embeddings": missing_embeddings[:20],
                "redundant_collections": [],
            }
        if collection is None:
            managed_names = all_managed_names | all_stage_names
        else:
            managed_names = all_managed_names & {
                self._chroma_collection_name(collection),
                self._legacy_chroma_collection_name(collection),
            }
            managed_names |= {
                name
                for name in all_stage_names
                if name.startswith(self._stage_collection_prefix(collection))
            }
        redundant = sorted(managed_names - used_physical_names)
        health = {
            "healthy": not missing_embeddings and all(item["healthy"] for item in reports),
            "probe_performed": True,
            "provider": self.provider,
            "path": str(self.persist_path),
            "collections": reports,
            "missing_embedding_count": len(missing_embeddings),
            "missing_embeddings": missing_embeddings[:20],
            "redundant_collections": redundant,
        }
        if (
            _retry_stale_client
            and self._has_stale_hnsw_reader_error(health)
        ):
            try:
                refreshed = self._refresh_client()
            except Exception as exc:
                health["client_refresh_error"] = f"{type(exc).__name__}: {exc}"
                return health
            if refreshed:
                return self.health_check(
                    chunks,
                    collection=collection,
                    _retry_stale_client=False,
                )
        return health

    def cleanup_redundant_collections(
        self,
        chunks: list[LocalChunk],
        *,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Remove only managed Chroma collections unused by authoritative chunks.

        Redundancy is computed by the same full-library health probe used for
        reporting.  Active logical collections, LocalRAG documents/chunks,
        embeddings, PaperStore records, and paper source files are untouched.
        """
        before = self.health_check(chunks)
        redundant = list(before.get("redundant_collections") or [])
        if not before.get("healthy"):
            return {
                "cleaned": False,
                "dry_run": dry_run,
                "planned_collections": redundant,
                "removed_collections": [],
                "health": before,
                "error": (
                    "active Chroma collections are unhealthy; redundant cleanup "
                    "cannot repair active ANN failures"
                ),
            }
        if dry_run or not redundant:
            return {
                "cleaned": not redundant,
                "dry_run": dry_run,
                "planned_collections": redundant,
                "removed_collections": [],
                "health": before,
            }

        client = self._ensure_client()
        listed_names = {
            self._collection_item_name(item)
            for item in self._list_collections(client)
        }
        allowed_prefixes = (f"{self.collection_prefix}_", "ggbot_stage_")
        targets = []
        for name in redundant:
            if name not in listed_names:
                raise RuntimeError(f"redundant collection disappeared before cleanup: {name}")
            if not name.startswith(allowed_prefixes):
                raise RuntimeError(f"refusing to delete unmanaged Chroma collection: {name}")
            targets.append(name)

        removed: list[str] = []
        for name in targets:
            client.delete_collection(name=name)
            removed.append(name)

        after = self.health_check(chunks)
        if not after.get("healthy") or after.get("redundant_collections"):
            raise RuntimeError(
                "redundant cleanup did not leave a healthy, non-redundant index: "
                f"{after}"
            )
        return {
            "cleaned": True,
            "dry_run": False,
            "planned_collections": redundant,
            "removed_collections": removed,
            "health": after,
        }

    def rebuild(
        self,
        chunks: list[LocalChunk],
        *,
        collection: str | None = None,
    ) -> dict[str, Any]:
        """Replace derived Chroma collections from authoritative local chunks.

        Every replacement collection is built and queried under a staging name
        before the old collection is removed. A full rebuild also removes stale
        legacy/unused ggbot collections. Paper metadata, source files, documents,
        and chunks are never touched here.
        """
        client = self._ensure_client()
        if collection is None and callable(getattr(client, "close", None)):
            return self._rebuild_full_database(chunks, current_client=client)
        if collection is not None:
            legacy_name = self._legacy_chroma_collection_name(collection)
            conflicting_collections = sorted({
                chunk.collection
                for chunk in chunks
                if chunk.collection != collection
                and self._legacy_chroma_collection_name(chunk.collection) == legacy_name
            })
            listed_names = {
                self._collection_item_name(item)
                for item in self._list_collections(client)
            }
            if legacy_name in listed_names and conflicting_collections:
                raise RuntimeError(
                    f"legacy Chroma collection '{legacy_name}' is shared by "
                    f"{[collection, *conflicting_collections]}; run a full rebuild "
                    "to split it without losing vectors"
                )
        grouped = self._group_chunks(chunks, collection=collection)
        stages: list[tuple[str, str, Any, int]] = []
        created_stages: list[Any] = []
        promoted: list[str] = []
        removed: list[str] = []
        backups: list[tuple[str, str, dict[str, Any]]] = []
        cleanup_warnings: list[str] = []
        try:
            for logical_name, collection_chunks in sorted(grouped.items()):
                if not collection_chunks:
                    continue
                target_name = self._chroma_collection_name(logical_name)
                stage_name = self._stage_collection_name(logical_name)
                stage = client.create_collection(
                    name=stage_name,
                    metadata={"ggbot_collection": logical_name, "ggbot_staging": True},
                )
                created_stages.append(stage)
                self._upsert_collection(stage, collection_chunks)
                actual_count = int(stage.count())
                if actual_count != len(collection_chunks):
                    raise RuntimeError(
                        f"staging count mismatch for {logical_name}: "
                        f"expected {len(collection_chunks)}, got {actual_count}"
                    )
                probe = stage.query(
                    query_embeddings=[collection_chunks[0].embedding],
                    n_results=1,
                    include=["metadatas", "distances"],
                )
                if not (probe.get("ids") or [[]])[0]:
                    raise RuntimeError(f"staging probe failed for {logical_name}")
                stages.append((logical_name, target_name, stage, len(collection_chunks)))

            current_stage_names = {stage.name for _, _, stage, _ in stages}
            listed_names = {
                self._collection_item_name(item)
                for item in self._list_collections(client)
            }
            existing = {
                name
                for name in listed_names
                if name.startswith(f"{self.collection_prefix}_")
            }
            stale_stages = {
                name
                for name in listed_names
                if name.startswith("ggbot_stage_") and name not in current_stage_names
            }
            if collection is None:
                remove_names = set(existing) | stale_stages
            else:
                stage_prefix = self._stage_collection_prefix(collection)
                remove_names = {
                    self._chroma_collection_name(collection),
                    self._legacy_chroma_collection_name(collection),
                } & existing
                remove_names |= {
                    name for name in stale_stages if name.startswith(stage_prefix)
                }
            # Keep the last working collections available until every target
            # has passed a query under its final name, including scoped swaps.
            for name in sorted(remove_names):
                old = client.get_collection(name=name)
                backup = f"ggbot_backup_{uuid.uuid4().hex}"
                metadata = dict(old.metadata or {})
                old.modify(name=backup, metadata={**metadata, "ggbot_previous_name": name})
                backups.append((name, backup, metadata))

            for logical_name, target_name, stage, _ in stages:
                stage.modify(name=target_name, metadata={"ggbot_collection": logical_name})
                promoted.append(target_name)
            self._refresh_client()
            client = self._ensure_client()
            health = self.health_check(chunks, collection=collection)
            if not health.get("healthy"):
                raise RuntimeError(f"rebuilt Chroma index failed health check: {health}")
        except Exception as exc:
            client = self._ensure_client()
            errors = []
            for stage in created_stages:
                try:
                    client.delete_collection(name=stage.name)
                except Exception as cleanup_error:
                    errors.append(f"{stage.name}: {cleanup_error}")
            for name, backup, metadata in reversed(backups):
                try:
                    client.get_collection(name=backup).modify(
                        name=name, metadata=metadata or {"ggbot_restored": True})
                except Exception as restore_error:
                    errors.append(f"{backup} -> {name}: {restore_error}")
            self._refresh_client()
            if errors:
                raise RuntimeError(f"{exc}. Rollback incomplete: {'; '.join(errors)}") from exc
            raise

        client = self._ensure_client()
        for name, backup, _ in backups:
            try:
                client.delete_collection(name=backup)
                removed.append(name)
            except Exception as exc:
                cleanup_warnings.append(f"{backup}: {exc}")
        return {
            "rebuilt": True,
            "collection": collection,
            "collection_count": len(stages),
            "chunk_count": sum(item[3] for item in stages),
            "removed_collections": removed,
            "promoted_collections": promoted,
            "cleanup_warning": "; ".join(cleanup_warnings),
            "health": health,
        }

    def _rebuild_full_database(
        self,
        chunks: list[LocalChunk],
        *,
        current_client: Any,
    ) -> dict[str, Any]:
        """Build a fresh Chroma database and atomically replace derived data.

        Local JSONL documents/chunks and paper source files are authoritative
        and remain untouched. The previous Chroma directory is retained as a
        rollback copy until a newly opened client has queried every installed
        collection successfully.
        """
        if self.persist_path.is_symlink() or (
            hasattr(self.persist_path, "is_junction")
            and self.persist_path.is_junction()
        ):
            raise RuntimeError(
                f"refusing to replace linked Chroma path: {self.persist_path}"
            )

        token = uuid.uuid4().hex[:12]
        staging_path = self.persist_path.with_name(
            f"{self.persist_path.name}.rebuild-{token}"
        )
        backup_path = self.persist_path.with_name(
            f"{self.persist_path.name}.backup-{token}"
        )
        grouped = self._group_chunks(chunks, collection=None)
        promoted = sorted(
            self._chroma_collection_name(logical_name)
            for logical_name, collection_chunks in grouped.items()
            if collection_chunks
        )
        try:
            removed = sorted({
                self._collection_item_name(item)
                for item in self._list_collections(current_client)
                if (
                    self._collection_item_name(item).startswith(
                        f"{self.collection_prefix}_"
                    )
                    or self._collection_item_name(item).startswith("ggbot_stage_")
                )
            })
        except Exception:
            # A damaged live index may not be enumerable. This is only report
            # metadata; rebuilding from authoritative chunks can still proceed.
            removed = []

        staging_index = ChromaVectorIndex(
            self.workspace,
            persist_path=staging_path,
            collection_prefix=self.collection_prefix,
        )
        original_moved = False
        replacement_installed = False
        try:
            staging_index.upsert_chunks(chunks)
            staging_health = staging_index.health_check(chunks)
            if not staging_health.get("healthy"):
                raise RuntimeError(
                    f"staging Chroma index failed health check: {staging_health}"
                )

            # Release SQLite and HNSW handles before directory renames on
            # Windows. Full rebuilds only take this path for clients exposing
            # Chroma's public close() lifecycle.
            if not staging_index._refresh_client():
                raise RuntimeError("staging Chroma client cannot be closed safely")
            if not self._refresh_client():
                raise RuntimeError("live Chroma client cannot be closed safely")

            if self.persist_path.exists():
                self.persist_path.replace(backup_path)
                original_moved = True
            staging_path.replace(self.persist_path)
            replacement_installed = True

            final_health = self.health_check(chunks)
            if not final_health.get("healthy"):
                raise RuntimeError(
                    f"installed Chroma index failed health check: {final_health}"
                )
        except Exception as rebuild_error:
            for index in (staging_index, self):
                try:
                    index._refresh_client()
                except Exception:
                    pass
            rollback_error: Exception | None = None
            try:
                if replacement_installed and self.persist_path.exists():
                    self._remove_derived_path(self.persist_path)
                if original_moved and backup_path.exists():
                    backup_path.replace(self.persist_path)
                self._client = None
            except Exception as exc:
                rollback_error = exc
            try:
                if staging_path.exists():
                    self._remove_derived_path(staging_path)
            except Exception:
                pass
            if rollback_error is not None:
                raise RuntimeError(
                    f"full Chroma rebuild failed ({type(rebuild_error).__name__}: "
                    f"{rebuild_error}) and rollback failed "
                    f"({type(rollback_error).__name__}: {rollback_error}); "
                    f"rollback data remains at {backup_path}"
                ) from rebuild_error
            raise

        cleanup_warning = ""
        if backup_path.exists():
            try:
                self._remove_derived_path(backup_path)
            except Exception as exc:
                cleanup_warning = (
                    "replacement is healthy but old derived backup cleanup failed: "
                    f"{type(exc).__name__}: {exc}; path={backup_path}"
                )
        return {
            "rebuilt": True,
            "collection": None,
            "collection_count": len(promoted),
            "chunk_count": sum(len(items) for items in grouped.values()),
            "removed_collections": removed,
            "promoted_collections": promoted,
            "health": final_health,
            "rebuild_strategy": "fresh_database_swap",
            "cleanup_warning": cleanup_warning,
        }

    @staticmethod
    def _remove_derived_path(path: Path) -> None:
        """Remove one exact derived-index path without following links."""
        if path.is_symlink() or (
            hasattr(path, "is_junction") and path.is_junction()
        ):
            path.unlink()
            return
        if path.exists():
            shutil.rmtree(path)

    def upsert_chunks(self, chunks: list[LocalChunk]) -> None:
        if not chunks:
            return
        client = self._ensure_client()
        grouped: dict[str, list[LocalChunk]] = {}
        for chunk in chunks:
            if chunk.embedding:
                grouped.setdefault(chunk.collection, []).append(chunk)
        for collection_name, collection_chunks in grouped.items():
            try:
                collection, _ = self._get_collection_for_logical(client, collection_name)
            except Exception:
                collection = client.create_collection(
                    name=self._chroma_collection_name(collection_name),
                    metadata={"ggbot_collection": collection_name},
                )
            self._upsert_collection(collection, collection_chunks)

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int,
        collections: list[str],
        document_id: str | None = None,
    ) -> list[VectorSearchHit]:
        if not query_embedding or top_k <= 0:
            return []
        client = self._ensure_client()
        hits: list[VectorSearchHit] = []
        for raw_collection in collections:
            try:
                collection, _ = self._get_collection_for_logical(client, raw_collection)
            except Exception as exc:
                raise RuntimeError(
                    f"Chroma collection for '{raw_collection}' is unavailable: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": top_k,
                "include": ["metadatas", "distances"],
            }
            if document_id is not None:
                query_kwargs["where"] = {"document_id": document_id}
            result = collection.query(**query_kwargs)
            ids = (result.get("ids") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            metadatas = (result.get("metadatas") or [[]])[0]
            for chunk_id, distance, metadata in zip(ids, distances, metadatas):
                score = 1.0 / (1.0 + float(distance))
                hits.append(VectorSearchHit(
                    chunk_id=str(chunk_id),
                    score=score,
                    metadata=without_legacy_paper_fields(metadata or {}),
                ))
        hits.sort(key=lambda item: (-item.score, item.chunk_id))
        return hits[:top_k]

    def delete_document(self, doc_id: str, *, collection: str | None = None) -> None:
        client = self._ensure_client()
        if collection is None:
            names = [
                self._collection_item_name(item)
                for item in self._list_collections(client)
                if self._collection_item_name(item).startswith(f"{self.collection_prefix}_")
            ]
        else:
            names = list(dict.fromkeys([
                self._chroma_collection_name(collection),
                self._legacy_chroma_collection_name(collection),
            ]))
        failures: list[str] = []
        for name in names:
            try:
                chroma_collection = client.get_collection(name=name)
                chroma_collection.delete(where={"document_id": doc_id})
            except Exception as exc:
                # Missing collections are harmless; every other error must be
                # visible so reindex/delete cannot report false success.
                if self._is_missing_collection_error(exc):
                    continue
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
        if failures:
            raise RuntimeError("; ".join(failures))

    @staticmethod
    def _group_chunks(
        chunks: list[LocalChunk],
        *,
        collection: str | None,
    ) -> dict[str, list[LocalChunk]]:
        grouped: dict[str, list[LocalChunk]] = {}
        for chunk in chunks:
            if collection is not None and chunk.collection != collection:
                continue
            if chunk.embedding:
                grouped.setdefault(chunk.collection, []).append(chunk)
        if collection is not None:
            grouped.setdefault(collection, [])
        return grouped

    def _get_collection_for_logical(self, client: Any, collection: str) -> tuple[Any, bool]:
        current_name = self._chroma_collection_name(collection)
        try:
            return client.get_collection(name=current_name), False
        except Exception as current_error:
            legacy_name = self._legacy_chroma_collection_name(collection)
            if legacy_name == current_name:
                raise current_error
            try:
                return client.get_collection(name=legacy_name), True
            except Exception:
                raise current_error

    def _upsert_collection(self, collection: Any, chunks: list[LocalChunk]) -> None:
        collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=[chunk.embedding for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                self._metadata_for_chroma({
                    **chunk.metadata,
                    "collection": chunk.collection,
                    "document_id": chunk.document_id,
                })
                for chunk in chunks
            ],
        )

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import chromadb  # type: ignore[import-not-found]
            from chromadb.config import Settings as ChromaSettings  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "chromadb is not installed. Install ggbot with the rag extra or "
                "add chromadb to the environment."
            ) from exc
        self.persist_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        return self._client

    def _refresh_client(self) -> bool:
        """Close a persistent Chroma client so the next access reloads segments.

        Chroma 1.x exposes ``Client.close()``. Fake/older clients without that
        lifecycle API are left untouched so compatibility callers keep working.
        """
        client = self._client
        if client is None:
            return True
        close = getattr(client, "close", None)
        if not callable(close):
            return False
        self._client = None
        try:
            close()
        except Exception:
            self._client = client
            raise
        self._import_error = ""
        return True

    @staticmethod
    def _has_stale_hnsw_reader_error(health: dict[str, Any]) -> bool:
        errors = [str(health.get("error", ""))]
        errors.extend(
            str(item.get("error", ""))
            for item in health.get("collections", [])
            if isinstance(item, dict)
        )
        return any(
            "error creating hnsw segment reader" in error.casefold()
            and "nothing found on disk" in error.casefold()
            for error in errors
        )

    def _chroma_collection_name(self, collection: str) -> str:
        logical_name = collection.strip()
        clean = re.sub(r"[^A-Za-z0-9_-]+", "_", logical_name or "default")
        clean = (clean.strip("_") or "default")[:36]
        digest = hashlib.sha256(logical_name.encode("utf-8")).hexdigest()[:10]
        return f"{self.collection_prefix}_{clean}_{digest}"[:63]

    def _legacy_chroma_collection_name(self, collection: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9_-]+", "_", collection.strip() or "default")
        clean = clean.strip("_") or "default"
        name = f"{self.collection_prefix}_{clean}"
        if len(name) < 3:
            name = f"{name}_collection"
        return name[:63]

    def _stage_collection_name(self, collection: str) -> str:
        token = uuid.uuid4().hex[:12]
        return f"{self._stage_collection_prefix(collection)}{token}"[:63]

    @staticmethod
    def _stage_collection_prefix(collection: str) -> str:
        digest = hashlib.sha256(collection.encode("utf-8")).hexdigest()[:8]
        return f"ggbot_stage_{digest}_"

    @staticmethod
    def _list_collections(client: Any) -> list[Any]:
        """List every collection instead of relying on Chroma's first page."""
        values: list[Any] = []
        offset = 0
        page_size = 100
        while True:
            try:
                page = list(client.list_collections(limit=page_size, offset=offset))
            except TypeError:
                # Compatibility with older/fake clients without pagination.
                return list(client.list_collections())
            values.extend(page)
            if len(page) < page_size:
                return values
            offset += len(page)

    @staticmethod
    def _collection_item_name(item: Any) -> str:
        return str(getattr(item, "name", item))

    @staticmethod
    def _is_missing_collection_error(exc: Exception) -> bool:
        message = str(exc).casefold()
        return "does not exist" in message or "not found" in message

    @staticmethod
    def _metadata_for_chroma(metadata: dict[str, Any]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in metadata.items():
            if value is None or isinstance(value, str | int | float | bool):
                output[key] = value
            elif isinstance(value, list | dict):
                output[key] = json.dumps(value, ensure_ascii=False)
            else:
                output[key] = str(value)
        return output
