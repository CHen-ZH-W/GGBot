"""Standalone JSON-lines ColPali worker for the configured document-processing interpreter."""

import contextlib
import hashlib
import heapq
import json
import os
import sys
import uuid
from functools import lru_cache
from pathlib import Path

FORMAT = "ggbot.colpali.pages.v1"
PAGE_DPI = 120


@lru_cache(maxsize=256)
def checked_digest(path, size, mtime, ctime):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def digest(path):
    stat = path.stat()
    return checked_digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def revision(spec):
    # Local HF snapshots carry the immutable revision in their directory name.
    path = Path(spec["model"])
    if path.is_dir() and path.parent.name == "snapshots":
        return path.name
    if path.is_dir():
        files = sorted({*path.glob("*.json"), *path.glob("*.model"), *path.glob("*.safetensors")})
        return hashlib.sha256(json.dumps([(p.name, digest(p)) for p in files]).encode()).hexdigest()
    return spec["revision"]


class Encoder:
    def __init__(self, spec):
        import torch
        from transformers import ColPaliForRetrieval, ColPaliProcessor

        self.torch = torch
        device = spec["device"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        dtype = (
            torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        )
        opts = {"local_files_only": True, "revision": spec["revision"]}
        self.model = (
            ColPaliForRetrieval.from_pretrained(spec["model"], torch_dtype=dtype, **opts)
            .to(self.device)
            .eval()
        )
        self.processor = ColPaliProcessor.from_pretrained(spec["model"], **opts)
        resolved = getattr(self.model.config, "_commit_hash", None)
        self.identity = {"model": spec["model"], "revision": resolved or revision(spec)}

    def encode(self, **kwargs):
        inp = self.processor(return_tensors="pt", **kwargs).to(self.device)
        with self.torch.inference_mode():
            return self.model(**inp, use_cache=False).embeddings


def render(pdf, i):
    page = pdf[i]
    try:
        bitmap = page.render(scale=PAGE_DPI / 72)
        try:
            return bitmap.to_pil().convert("RGB")
        finally:
            bitmap.close()
    finally:
        page.close()


def build(encoder, source, dest, doc_id):
    import pypdfium2 as pdfium
    from safetensors.torch import save_file

    dest.mkdir(parents=True, exist_ok=True)
    sha = digest(source)
    prefix = uuid.uuid4().hex
    shards = []
    with pdfium.PdfDocument(source) as pdf:
        if not len(pdf):
            raise ValueError("PDF has no pages")
        for start in range(0, len(pdf), 16):
            parts = []
            for i in range(start, min(start + 16, len(pdf)), 2):
                images = [render(pdf, j) for j in range(i, min(i + 2, len(pdf)))]
                try:
                    parts.append(encoder.encode(images=images).to("cpu", dtype=encoder.torch.bfloat16))
                finally:
                    for image in images:
                        image.close()
            tensor = encoder.torch.cat(parts)
            if not encoder.torch.isfinite(tensor).all():
                raise ValueError("Non-finite ColPali vectors")
            part = dest / f"{prefix}-{start+1}.safetensors"
            shape = list(tensor.shape)
            save_file(
                {"pages": tensor},
                str(part),
                metadata={
                    "doc_id": doc_id,
                    "source_sha256": sha,
                    "revision": encoder.identity["revision"],
                    "first_page": str(start + 1),
                },
            )
            shards.append(
                {"file": part.name, "first_page": start + 1, "shape": shape, "sha256": digest(part)}
            )
        count = len(pdf)
    if digest(source) != sha:
        raise ValueError("PDF changed while ColPali was indexing it")
    index = {
        "format": FORMAT,
        "doc_id": doc_id,
        "source_sha256": sha,
        **encoder.identity,
        "render_dpi": PAGE_DPI,
        "pages": count,
        "dtype": "bfloat16",
        "shards": shards,
    }
    tmp = dest / f"{prefix}.json"
    tmp.write_text(json.dumps(index, ensure_ascii=False), encoding="utf8")
    os.replace(tmp, dest / "index.json")
    return {"pages": count, "source_sha256": sha, **encoder.identity}


def score_document(encoder, query, doc):
    from safetensors import safe_open

    base = Path(doc["path"])
    index = json.loads((base / "index.json").read_text(encoding="utf8"))
    required = {"format": FORMAT, "doc_id": doc["doc_id"], "source_sha256": doc["sha"], **encoder.identity}
    if any(index.get(k) != v for k, v in required.items()):
        raise ValueError("Index identity differs from active PDF or configured ColPali model")
    scores = []
    for shard in index["shards"]:
        filename = shard["file"]
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("Invalid shard name")
        path = (base / filename).resolve()
        if path.parent != base.resolve() or digest(path) != shard["sha256"]:
            raise ValueError("ColPali shard verification failed")
        with safe_open(path, framework="pt") as f:
            meta = f.metadata()
            if (
                meta["doc_id"] != doc["doc_id"]
                or meta["source_sha256"] != doc["sha"]
                or meta["revision"] != index["revision"]
                or int(meta["first_page"]) != len(scores) + 1
                or shard["first_page"] != len(scores) + 1
            ):
                raise ValueError("ColPali shard identity or page offsets differ")
            values = f.get_tensor("pages")
            if (
                list(values.shape) != shard["shape"]
                or values.ndim != 3
                or values.shape[-1] != query.shape[-1]
            ):
                raise ValueError("ColPali shard shape differs")
            for start in range(0, len(values), 8):
                passage = values[start : start + 8].to(device=encoder.device, dtype=encoder.torch.float32)
                batch = encoder.processor.score_retrieval(query, passage, batch_size=8)[0]
                if not encoder.torch.isfinite(batch).all():
                    raise ValueError("Non-finite MaxSim score")
                scores.extend(batch.tolist())
    if len(scores) != index["pages"] or not scores:
        raise ValueError("ColPali page count differs")
    return scores


def search(encoder, request):
    query = encoder.encode(text=[request["query"]], truncation=False).float()
    best = []
    errors = []
    for doc in request["docs"]:
        try:
            scores = score_document(encoder, query, doc)
            best.extend(
                {"doc_id": doc["doc_id"], "page": i, "score": score} for i, score in enumerate(scores, 1)
            )
            best = heapq.nsmallest(
                request["top_k"], best, key=lambda h: (-h["score"], h["doc_id"], h["page"])
            )
        except Exception as e:
            errors.append({"doc_id": doc["doc_id"], "error": f"{type(e).__name__}: {e}"})
    return {"hits": best, "errors": errors}


def main():
    encoder = None
    previous = None
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                req = json.loads(line)
                spec = req["spec"]
                if encoder is None or previous != spec:
                    encoder = None
                    encoder = Encoder(spec)
                    previous = spec
                if req["action"] == "build":
                    data = build(encoder, Path(req["source"]), Path(req["dest"]), req["doc_id"])
                elif req["action"] == "search":
                    data = search(encoder, req)
                else:
                    raise ValueError("Unknown ColPali request")
            response = {"data": data}
        except Exception as exc:
            response = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
