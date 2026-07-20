"""PDF extraction helpers for research paper ingestion."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PDF_INSTALL_HINT = (
    "PDF support requires pypdf>=4.0. Refresh the editable install with "
    "`python -m pip install -e .`, or install `pypdf>=4.0` in the active "
    "ggbot environment."
)


class PDFDependencyError(RuntimeError):
    """Raised when PDF support is used without the required dependency."""


@dataclass
class PDFExtraction:
    """Best-effort text and metadata extracted from a PDF."""

    text: str = ""
    title: str = ""
    authors: list[str] | None = None
    first_page_text: str = ""
    doc_hash: str = ""
    images: list[dict[str, Any]] | None = None
    extraction_backend: str = "pypdf"


def extract_pdf_text(path: str | Path) -> str:
    """Extract text from a PDF with a clear dependency error."""
    return extract_pdf(path).text


def extract_pdf(
    path: str | Path,
    *,
    image_storage_dir: str | Path | None = None,
    extract_images: bool = True,
) -> PDFExtraction:
    """Extract Markdown-ish text, metadata, and optional image refs from a PDF."""
    source = Path(path).expanduser()
    doc_hash = _compute_file_hash(source)
    pypdf_data = _extract_with_pypdf(source)
    markdown_text, backend = _extract_markdown_text(source, fallback_text=pypdf_data.text)
    if not markdown_text.strip():
        markdown_text = pypdf_data.text

    images: list[dict[str, Any]] = []
    if extract_images and image_storage_dir is not None:
        markdown_text, images = _extract_images(
            source,
            markdown_text,
            doc_hash=doc_hash,
            image_storage_dir=Path(image_storage_dir),
        )

    return PDFExtraction(
        text=markdown_text,
        title=pypdf_data.title,
        authors=pypdf_data.authors,
        first_page_text=pypdf_data.first_page_text,
        doc_hash=doc_hash,
        images=images,
        extraction_backend=backend,
    )


def _extract_with_pypdf(path: Path) -> PDFExtraction:
    reader = _make_pypdf_reader(path)
    _try_empty_password(reader)
    metadata = getattr(reader, "metadata", None) or {}
    pages = list(getattr(reader, "pages", []) or [])

    page_texts: list[str] = []
    for page in pages:
        try:
            page_texts.append(page.extract_text() or "")
        except Exception:
            page_texts.append("")
    first_page = next((text for text in page_texts if text.strip()), "")
    return PDFExtraction(
        text="\n\n".join(text for text in page_texts if text.strip()),
        title=str(_metadata_get(metadata, "/Title") or "").strip(),
        authors=_split_authors(str(_metadata_get(metadata, "/Author") or "")),
        first_page_text=first_page,
    )


def _extract_markdown_text(path: Path, *, fallback_text: str) -> tuple[str, str]:
    try:
        from markitdown import MarkItDown  # type: ignore[import-not-found]
    except ImportError:
        return fallback_text, "pypdf"
    try:
        result = MarkItDown().convert(str(path))
        text = result.text_content if hasattr(result, "text_content") else str(result)
        return str(text or "").strip(), "markitdown"
    except Exception:
        return fallback_text, "pypdf"


def _extract_images(
    path: Path,
    text: str,
    *,
    doc_hash: str,
    image_storage_dir: Path,
) -> tuple[str, list[dict[str, Any]]]:
    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError:
        return text, []

    image_dir = image_storage_dir / doc_hash[:16]
    image_dir.mkdir(parents=True, exist_ok=True)
    images: list[dict[str, Any]] = []
    modified_text = text
    doc = None
    try:
        doc = fitz.open(path)
        for page_index in range(len(doc)):
            page = doc[page_index]
            for image_index, image_info in enumerate(page.get_images(full=True)):
                try:
                    xref = image_info[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image.get("image", b"")
                    image_ext = str(base_image.get("ext") or "png")
                    if not image_bytes:
                        continue
                    image_id = _image_id(doc_hash, page_index + 1, image_index + 1)
                    image_path = image_dir / f"{image_id}.{image_ext}"
                    image_path.write_bytes(image_bytes)
                    placeholder = f"[IMAGE: {image_id}]"
                    insert_position = len(modified_text)
                    modified_text = f"{modified_text.rstrip()}\n\n{placeholder}\n"
                    images.append({
                        "id": image_id,
                        "path": str(image_path),
                        "page": page_index + 1,
                        "text_offset": insert_position,
                        "text_length": len(placeholder),
                        "position": {
                            "width": int(base_image.get("width") or 0),
                            "height": int(base_image.get("height") or 0),
                            "page": page_index + 1,
                            "index": image_index,
                        },
                    })
                except Exception:
                    continue
    except Exception:
        return text, []
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
    return modified_text, images


def _make_pypdf_reader(path: Path) -> Any:
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError as exc:
        raise PDFDependencyError(PDF_INSTALL_HINT) from exc
    return PdfReader(str(path))


def _try_empty_password(reader: Any) -> None:
    try:
        if getattr(reader, "is_encrypted", False):
            reader.decrypt("")
    except Exception:
        pass


def _metadata_get(metadata: Any, key: str) -> Any:
    if hasattr(metadata, "get"):
        return metadata.get(key)
    return None


def _compute_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_id(doc_hash: str, page: int, sequence: int) -> str:
    return f"{doc_hash[:8]}_{page}_{sequence}"


def _split_authors(raw: str) -> list[str]:
    raw = raw.strip().strip("[]")
    if not raw:
        return []
    if " and " in raw:
        return [item.strip().strip("\"'") for item in raw.split(" and ") if item.strip()]
    return [item.strip().strip("\"'") for item in re.split(r",|;", raw) if item.strip()]
