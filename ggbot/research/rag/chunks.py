"""Section-aware document chunking for the local retrieval store."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from ggbot.research.papers import without_legacy_paper_fields


@dataclass
class LocalDocument:
    doc_id: str
    title: str
    source_path: str = ""
    collection: str = "default"
    content_hash: str = ""
    source_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.metadata = without_legacy_paper_fields(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LocalDocument":
        return cls(
            doc_id=str(data.get("doc_id", "")),
            title=str(data.get("title", "")),
            source_path=str(data.get("source_path", "")),
            collection=str(data.get("collection", "default")),
            content_hash=str(data.get("content_hash", "")),
            source_hash=str(data.get("source_hash", "")),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class LocalChunk:
    chunk_id: str
    document_id: str
    text: str
    collection: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.metadata = without_legacy_paper_fields(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LocalChunk":
        return cls(
            chunk_id=str(data.get("chunk_id", "")),
            document_id=str(data.get("document_id", "")),
            text=str(data.get("text", "")),
            collection=str(data.get("collection", "default")),
            metadata=data.get("metadata", {}) or {},
            embedding=data.get("embedding", []) or [],
        )


@dataclass
class _SectionFragment:
    text: str
    section: str = ""
    section_path: list[str] = field(default_factory=list)

@dataclass
class DocumentChunker:
    """Split a source into chunks with stable section citations and embeddings."""

    chunk_size: int
    chunk_overlap: int
    embedding_dimensions: int
    embed: Callable[..., list[float]]

    _MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")

    def split(self, document: LocalDocument, text: str) -> list[LocalChunk]:
        fragments = self._split_text_with_sections(text)
        chunks: list[LocalChunk] = []
        cursor = 0
        for index, fragment in enumerate(fragments):
            start = text.find(fragment.text[:80], cursor)
            if start < 0:
                start = cursor
            end = min(len(text), start + len(fragment.text))
            cursor = max(end - self.chunk_overlap, end)
            content_hash = hashlib.sha256(fragment.text.encode("utf-8")).hexdigest()[:8]
            chunk_id = f"{document.doc_id}_{index:04d}_{content_hash}"
            metadata = self._chunk_metadata(document, fragment, index, start, end)
            chunks.append(
                LocalChunk(
                    chunk_id=chunk_id,
                    document_id=document.doc_id,
                    text=fragment.text,
                    collection=document.collection,
                    metadata=metadata,
                    embedding=self.embed(fragment.text, dimensions=self.embedding_dimensions),
                )
            )
        return chunks

    def _chunk_metadata(
        self,
        document: LocalDocument,
        fragment: _SectionFragment,
        index: int,
        start: int,
        end: int,
    ) -> dict[str, Any]:
        metadata = dict(document.metadata)
        doc_images = metadata.pop("images", []) or []
        image_refs = self._image_refs(fragment.text)
        chunk_images = []
        if image_refs and isinstance(doc_images, list):
            by_id = {
                str(image.get("id")): image
                for image in doc_images
                if isinstance(image, dict) and image.get("id")
            }
            chunk_images = [by_id[image_id] for image_id in image_refs if image_id in by_id]
        metadata.update({
            "source_path": document.source_path,
            "source_ref": document.doc_id,
            "title": document.title,
            "collection": document.collection,
            "chunk_index": index,
            "start_offset": start,
            "end_offset": end,
            "section": fragment.section,
            "section_path": fragment.section_path,
            "citation": self._format_chunk_citation(document, fragment, index),
            "image_refs": image_refs,
        })
        if chunk_images:
            metadata["images"] = chunk_images
            metadata["page"] = chunk_images[0].get("page")
        return metadata

    def _split_text_with_sections(self, text: str) -> list[_SectionFragment]:
        sections = self._split_sections(text)
        if len(sections) == 1 and not sections[0].section:
            return [_SectionFragment(text=fragment) for fragment in self._split_text(text)]

        fragments: list[_SectionFragment] = []
        for section in sections:
            for fragment in self._split_text(section.text):
                fragments.append(_SectionFragment(
                    text=fragment,
                    section=section.section,
                    section_path=section.section_path,
                ))
        return fragments

    def _split_sections(self, text: str) -> list[_SectionFragment]:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized:
            return []
        sections: list[_SectionFragment] = []
        heading_stack: list[str] = []
        current_lines: list[str] = []
        current_path: list[str] = []

        def flush() -> None:
            body = "\n".join(current_lines).strip()
            if not body:
                return
            sections.append(_SectionFragment(
                text=body,
                section=current_path[-1] if current_path else "",
                section_path=list(current_path),
            ))

        fence = ""
        for line in normalized.splitlines():
            marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
            if fence:
                current_lines.append(line)
                if marker and marker[1].startswith(fence) and not marker[2].strip():
                    fence = ""
                continue
            if marker:
                fence = marker[1]
                current_lines.append(line)
                continue
            match = self._MARKDOWN_HEADING_RE.match(line.strip())
            if match:
                flush()
                level = len(match.group(1))
                title = self._clean_section_title(match.group(2))
                heading_stack = heading_stack[:level - 1]
                heading_stack.append(title)
                current_path = list(heading_stack)
                current_lines = [line]
                continue
            current_lines.append(line)
        flush()
        return sections or [_SectionFragment(text=normalized)]

    def _format_chunk_citation(
        self,
        document: LocalDocument,
        fragment: _SectionFragment,
        index: int,
    ) -> str:
        citation = document.title or document.doc_id
        if fragment.section_path:
            section_path = list(fragment.section_path)
            if section_path and section_path[0].casefold() == citation.casefold():
                section_path = section_path[1:]
            if section_path:
                citation += " § " + " > ".join(section_path)
        return f"{citation} [chunk {index + 1}]"

    @staticmethod
    def _clean_section_title(title: str) -> str:
        return re.sub(r"\s+", " ", title.strip().strip("#")).strip()

    def _split_text(self, text: str) -> list[str]:
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if len(text) <= self.chunk_size:
            return [text]

        fragments: list[str] = []
        current = ""
        for part in self._split_by_separators(text, ["\n\n", "\n", ". ", " ", ""]):
            if not part:
                continue
            candidate = part if not current else current + "\n" + part
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue
            if current:
                fragments.append(current.strip())
            if len(part) <= self.chunk_size:
                current = part
            else:
                fragments.extend(self._window_split(part))
                current = ""
        if current.strip():
            fragments.append(current.strip())
        return self._add_overlap(fragments)

    def _split_by_separators(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size or not separators:
            return [text]
        sep = separators[0]
        if sep == "":
            return self._window_split(text)
        parts = [part.strip() for part in text.split(sep) if part.strip()]
        if len(parts) == 1:
            return self._split_by_separators(text, separators[1:])
        output: list[str] = []
        for part in parts:
            output.extend(self._split_by_separators(part, separators[1:]))
        return output

    def _window_split(self, text: str) -> list[str]:
        chunks: list[str] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0
        while start < len(text):
            chunk = text[start:start + self.chunk_size].strip()
            if chunk:
                chunks.append(chunk)
            start += step
        return chunks

    def _add_overlap(self, chunks: list[str]) -> list[str]:
        if self.chunk_overlap == 0 or len(chunks) < 2:
            return chunks
        overlapped = [chunks[0]]
        for previous, current in zip(chunks, chunks[1:]):
            prefix = previous[-self.chunk_overlap:].strip()
            combined = (prefix + "\n" + current).strip() if prefix else current
            overlapped.append(combined[-self.chunk_size:])
        return overlapped

    @staticmethod
    def _image_refs(text: str) -> list[str]:
        return [match.strip() for match in re.findall(r"\[IMAGE:\s*([^\]]+)\]", text)]
