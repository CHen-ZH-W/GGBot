"""Run the agreed PDF pipeline using process-local adapters to MinerU 4.2.3.

The worker uses VLM layout and explicit figure groups, with existing native-text/post-OCR
and the shared high/xhigh formula implementations.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import io
import inspect
import json
import os
from pathlib import Path
import re
import threading
import time
import traceback

from figure_groups import analyze_container_children, collect_groups, container_members

ALLOW = {"pure_table", "pure_formula", "chart"}
DEFAULT_MAX_CONCURRENCY = 16
DEFAULT_N_PARALLEL = 8


def sha(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")


def field(raw, name):
    match = re.search(r"<\|" + name + r"_start\|>(.*?)<\|" + name + r"_end\|>", raw, re.S)
    return match.group(1).strip() if match else ""


class PipelineAdapters:
    def __init__(self, output, *, image_analysis=True):
        self.output = output
        self.image_analysis = image_analysis
        self.patches = []
        self.lock = threading.RLock()
        self.page_ids = {}
        self.block_records = {}
        self.block_refs = []
        self.input_records = {}
        self.regions = []
        self.requests = []
        self.routes = []
        self.native_table_calls_bypassed = 0
        self.figure_groups = []
        self.group_child_objects = set()
        self.group_child_refs = []

    def patch(self, owner, name, replacement):
        self.patches.append((owner, name, inspect.getattr_static(owner, name)))
        setattr(owner, name, replacement)

    def restore(self):
        for owner, name, old in reversed(self.patches):
            setattr(owner, name, old)

    def fingerprint(self, image):
        from PIL import Image

        if image is None:
            return None
        if isinstance(image, bytes):
            with Image.open(io.BytesIO(image)) as im:
                im = im.convert("RGB")
                return sha(str(im.size).encode() + im.tobytes())
        return sha(str(image.size).encode() + image.convert("RGB").tobytes())

    def install(self):
        from mineru.backend.analysis.pdf import window, tables
        from mineru.model.vlm.runtime import ModelSingleton
        from mineru_vl_utils.mineru_client import MinerUClientHelper
        from mineru_vl_utils.vlm_client.llama_cpp_engine_client import LlamaCppEngineVlmClient

        original_get_model = ModelSingleton.get_model

        def get_model(singleton, backend, model_path, server_url, *, model_name=None, **kwargs):
            if backend == "llama-cpp-engine":
                # Include slots in the cache key as well as the engine constructor.
                kwargs.setdefault("n_parallel", DEFAULT_N_PARALLEL)
            return original_get_model(
                singleton, backend, model_path, server_url, model_name=model_name, **kwargs
            )

        self.patch(ModelSingleton, "get_model", get_model)

        def bypass_native(model_list, *args, **kwargs):
            self.native_table_calls_bypassed += 1
            return tables._NativeTablePrioritySummary()

        self.patch(tables, "_apply_native_txt_table_priority", bypass_native)
        original_options = window._inference_options

        def options(state, effort, parse_mode, image_analysis):
            result = original_options(state, effort, parse_mode, image_analysis)
            if effort not in {"high", "xhigh"}:
                raise ValueError("This experiment requires high or xhigh extraction")
            result["image_analysis"] = self.image_analysis and image_analysis
            return result

        self.patch(window, "_inference_options", options)
        original_window = window._prepare_pdf_window

        def prepare_window(*args, **kwargs):
            state = original_window(*args, **kwargs)
            for offset, image in enumerate(state.images_pil_list):
                page = state.window.start + offset + 1
                self.page_ids[id(image)] = page
                image.save(self.output / "pages" / f"page-{page:02d}.jpg", quality=88)
                dump(
                    self.output / "layout" / f"page-{page:02d}.json",
                    state.vl_style_layout_blocks[offset],
                )
            print("LAYOUT_READY", len(state.images_pil_list), flush=True)
            return state

        self.patch(window, "_prepare_pdf_window", prepare_window)
        original_extract = MinerUClientHelper.prepare_for_extract
        original_eligible = MinerUClientHelper._is_eligible_for_image_analysis

        def eligible(block):
            return id(block) in self.group_child_objects or original_eligible(block)

        # Explicit subfigures may be smaller than the standalone-image threshold.
        self.patch(MinerUClientHelper, "_is_eligible_for_image_analysis", staticmethod(eligible))

        def prepare_extract(helper, image, blocks, not_extract_list=None, image_analysis=None):
            image_analysis = self.image_analysis and image_analysis is not False
            page = self.page_ids.get(id(image))
            if page is None:
                # Inline-formula recognition submits its own tiny crops, not page images.
                # Leave their established path unchanged; request timing still captures them.
                return original_extract(helper, image, blocks, not_extract_list, image_analysis)
            dump(
                self.output / "layout" / f"page-{page:02d}-extraction.json",
                [dict(b) for b in blocks],
            )
            grouped = {index for ids in container_members(blocks).values() for index in ids}
            self.group_child_objects.update(id(blocks[index]) for index in grouped)
            self.group_child_refs.extend(blocks[index] for index in grouped)
            with analyze_container_children(blocks):
                result = original_extract(helper, image, blocks, not_extract_list, image_analysis)
            crops, prompts, params, indices = result
            route = {
                "page": page,
                "image_analysis": image_analysis,
                "not_extract_list": not_extract_list,
                "selected": [],
                "skipped_visuals": [],
            }
            with self.lock:
                for crop, prompt, index in zip(crops, prompts, indices):
                    block = blocks[index]
                    key = f"p{page:02d}-region-{index:03d}"
                    filename = "inputs/" + key + ".png"
                    from PIL import Image

                    if isinstance(crop, bytes):
                        with Image.open(io.BytesIO(crop)) as im:
                            im.save(self.output / filename)
                    else:
                        crop.save(self.output / filename)
                    record = {
                        "id": key,
                        "page": page,
                        "bbox": list(block.bbox),
                        "source_type": block.type,
                        "prompt": prompt.strip(),
                        "input": filename,
                        "status": "submitted",
                    }
                    self.regions.append(record)
                    self.block_records[id(block)] = record
                    self.block_refs.append(block)
                    self.input_records[self.fingerprint(crop)] = key
                    route["selected"].append(
                        {"id": key, "source_type": block.type, "prompt": prompt.strip()}
                    )
                for index, block in enumerate(blocks):
                    if (
                        block.type in {"image", "chart", "image_block", "table"}
                        and index not in indices
                    ):
                        route["skipped_visuals"].append(
                            {"type": block.type, "bbox": list(block.bbox)}
                        )
                        if id(block) in self.group_child_objects or (
                            not image_analysis and block.type in {"image", "chart"}
                        ):
                            key = f"p{page:02d}-region-{index:03d}"
                            filename = "inputs/" + key + ".png"
                            x0, y0, x1, y1 = block.bbox
                            with image.crop(
                                (
                                    x0 * image.width,
                                    y0 * image.height,
                                    x1 * image.width,
                                    y1 * image.height,
                                )
                            ) as crop:
                                crop.save(self.output / filename)
                            self.regions.append(
                                {
                                    "id": key,
                                    "page": page,
                                    "bbox": list(block.bbox),
                                    "source_type": block.type,
                                    "status": "not_analyzed",
                                    "input": filename,
                                    "result_type": block.type,
                                    "parsed_content": "",
                                    "reason": (
                                        "image_analysis_disabled"
                                        if not image_analysis
                                        else "upstream extraction selector skipped this child"
                                    ),
                                }
                            )
                self.routes.append(route)
            return result

        self.patch(MinerUClientHelper, "prepare_for_extract", prepare_extract)
        original_post = MinerUClientHelper.post_process

        def post_process(helper, blocks):
            with self.lock:
                for block in blocks:
                    record = self.block_records.get(id(block))
                    if record is None:
                        continue
                    raw = block.content or ""
                    record["raw_characters"] = len(raw)
                    record["raw_sha256"] = sha(raw.encode())
                    if record["source_type"] in {"image", "chart"}:
                        category = field(raw, "class").lower()
                        record["class"] = category
                        record["sub_class"] = field(raw, "sub_class").lower()
                        record["status"] = "retained" if category in ALLOW else "discarded"
                        if category not in ALLOW:
                            # Keep source evidence, discard all model-generated description/content.
                            block.content = ""
                            block.type = "image"
                            continue
                    else:
                        record["status"] = "retained"
                    record["raw_path"] = "raw/" + record["id"] + ".txt"
                    (self.output / record["raw_path"]).write_text(raw)
            result = original_post(helper, blocks)
            with self.lock:
                for block in result:
                    record = self.block_records.get(id(block))
                    if record:
                        record["result_type"] = block.type
                        record["content_characters"] = len(block.content or "")
                        record["parsed_content"] = block.content or ""
                dump(self.output / "audit" / "regions.json", self.regions)
            return result

        self.patch(MinerUClientHelper, "post_process", post_process)
        original_assets = window._attach_visual_block_images

        def attach_assets(model_list, images_list, page_start_index=0):
            self.capture_figure_groups(model_list, page_start_index)
            return original_assets(model_list, images_list, page_start_index=page_start_index)

        self.patch(window, "_attach_visual_block_images", attach_assets)
        original_predict = LlamaCppEngineVlmClient.predict
        original_aio = LlamaCppEngineVlmClient.aio_predict

        def record_request(image, prompt, started, error=None):
            finished = time.perf_counter()
            rec = {
                "region_id": self.input_records.get(self.fingerprint(image)),
                "prompt": prompt.strip(),
                "seconds": finished - started,
                "started_monotonic": started,
                "finished_monotonic": finished,
                "error": error,
            }
            with self.lock:
                self.requests.append(rec)
            print(
                "VLM_DONE",
                rec["region_id"] or "inline",
                prompt.strip(),
                round(rec["seconds"], 3),
                flush=True,
            )

        def predict(client, image, prompt="", sampling_params=None, priority=None):
            started = time.perf_counter()
            error = None
            try:
                return original_predict(client, image, prompt, sampling_params, priority)
            except BaseException as exc:
                error = repr(exc)
                raise
            finally:
                record_request(image, prompt, started, error)

        async def aio_predict(client, image, prompt="", sampling_params=None, priority=None):
            started = time.perf_counter()
            error = None
            try:
                return await original_aio(client, image, prompt, sampling_params, priority)
            except BaseException as exc:
                error = repr(exc)
                raise
            finally:
                record_request(image, prompt, started, error)

        self.patch(LlamaCppEngineVlmClient, "predict", predict)
        self.patch(LlamaCppEngineVlmClient, "aio_predict", aio_predict)

    def capture_figure_groups(self, model_list, page_start_index=0):
        """Save child results before the stock asset step collapses containers."""
        for offset, blocks in enumerate(model_list):
            page = page_start_index + offset + 1
            self.figure_groups.extend(collect_groups(blocks, self.regions, page))
        dump(self.output / "audit" / "figure_groups.json", self.figure_groups)


def preflight(pdf):
    import pypdfium2 as pdfium

    rows = []
    with pdfium.PdfDocument(str(pdf)) as document:
        for index in range(len(document)):
            page = document[index]
            textpage = page.get_textpage()
            text = textpage.get_text_bounded()
            rows.append(
                {
                    "page": index + 1,
                    "characters": len(text.strip()),
                    "replacement_characters": text.count("\ufffd"),
                    "size_points": list(page.get_size()),
                }
            )
            textpage.close()
            page.close()
    return rows


def run(pdf, output, layout="vlm", *, device="gpu", keep_models=False, image_analysis=True):
    from mineru.config import VlmConfig, get_config
    from mineru.backend.analysis.pdf.pipeline import analyze_pdf
    from mineru.backend.analyze import _build_model_json
    from mineru.integrations.docvortex import read_source_properties
    from docvortex.postprocess.document import model_json_to_middle_json
    from mineru.parser.base import ParseResult
    from mineru.parser.writer import FileBasedDataWriter
    from mineru.model.vlm.runtime import shutdown_cached_models
    from export_selected_result import export_result

    for package, expected in {
        "mineru": "4.2.3",
        "mineru-vl-utils": "2.0.9",
        "docvortex": "0.6.26",
    }.items():
        if metadata.version(package) != expected:
            raise RuntimeError(f"Review process-local adapters for changed {package} version")
    if device not in {"gpu", "cpu"}:
        raise ValueError("device must be gpu or cpu")
    expected_backend = "vulkan" if device == "gpu" else "cpu"
    if os.environ.get("MINERU_LLAMA_CPP_BACKEND") != expected_backend:
        raise RuntimeError(
            f"Set MINERU_LLAMA_CPP_BACKEND={expected_backend}; GPU also requires its Vulkan runtime"
        )
    output.mkdir(parents=True, exist_ok=False)
    for folder in ["pages", "layout", "inputs", "raw", "audit", "tables"]:
        (output / folder).mkdir()
    pdf_bytes = pdf.read_bytes()
    pages = preflight(pdf)
    config = get_config()
    # Keep the already-tested VLM GPU backend; explicitly use CPU ONNX small models.
    config.model.small_backend = "onnx"
    config.model.onnx_device = "cpu"
    settings = VlmConfig(engine="llama-cpp", max_concurrency=DEFAULT_MAX_CONCURRENCY)
    meta = {
        "status": "running",
        "started_at": now(),
        "source_pdf": str(pdf),
        "source_sha256": sha(pdf_bytes),
        "source_page_count": len(pages),
        "pages_requested": "all",
        "page_text_preflight": pages,
        "versions": {
            p: metadata.version(p)
            for p in ["mineru", "mineru-vl-utils", "docvortex", "mineru-llama-cpp", "pypdfium2"]
        },
        "model": "MinerU2.5-Pro-2605-1.2B",
        "quantization": "Q8_0",
        "vlm_backend": "llama-cpp Vulkan" if device == "gpu" else "llama-cpp CPU",
        "requested_device": device,
        "models_kept_loaded": keep_models,
        "max_concurrency": DEFAULT_MAX_CONCURRENCY,
        "n_parallel": DEFAULT_N_PARALLEL,
        "image_analysis": image_analysis,
        "small_models": "ONNX CPU",
        "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "layout_mode": layout,
        "policies": {
            "layout": (
                "VLM Layout Detection" if layout == "vlm" else "Standard dedicated small model"
            ),
            "text": "native first with existing post-OCR",
            "formula": "shared high/xhigh VLM and local MFR fallback",
            "tables": "VLM only; native priority bypassed",
            "images": (
                "Analyze subfigures individually; explicit image_block containers become top-level figure_groups"
                if image_analysis
                else "Skip Image Analysis; preserve original crops, figure_groups, captions and paragraph links"
            ),
            "image_classes_retained": sorted(ALLOW),
            "filter_stage": "after inference, before class conversion",
            "paragraphs": "mandatory continuation assembly before references and final output",
            "body_links": "explicit figure/table references to whole paragraphs",
            "chunking": False,
        },
        "limitations": [
            "Image analysis retains the upstream crop-size and table-absorption rules; skipped regions are listed.",
            "Figure identity comes from existing caption ownership; groups use explicit containers, never caption-order inference.",
            "Chart numbers are model-read values and may be approximate.",
        ],
    }
    dump(output / "run.json", meta)
    adapter = PipelineAdapters(output, image_analysis=image_analysis)
    adapter.install()
    started = time.perf_counter()
    try:
        print("FULL_PARSE_START", len(pages), "pages", output, flush=True)
        analysis = analyze_pdf(
            pdf_bytes,
            effort="xhigh" if layout == "vlm" else "high",
            parse_mode="auto",
            image_analysis=image_analysis,
            vlm_config=settings,
        )
        meta["parse_seconds"] = time.perf_counter() - started
        meta["resolved_parse_mode"] = analysis.parse_mode
        properties = read_source_properties(pdf_bytes, "pdf")
        model_json = _build_model_json(analysis, "pdf", None, properties)
        middle = model_json_to_middle_json(model_json)
        result = ParseResult(middle_json=middle)
        result.save(FileBasedDataWriter(str(output)))
        dump(output / "audit" / "regions.json", adapter.regions)
        dump(output / "audit" / "requests.json", adapter.requests)
        dump(output / "audit" / "routes.json", adapter.routes)
        meta["native_table_windows_bypassed"] = adapter.native_table_calls_bypassed
        meta["request_counts"] = dict(Counter(r["prompt"] for r in adapter.requests))
        meta["image_outcomes"] = dict(
            Counter(
                f"{r.get('class', 'unknown')}:{r['status']}"
                for r in adapter.regions
                if r["source_type"] in {"image", "chart"}
            )
        )
        meta["status"] = "assembling"
        dump(output / "run.json", meta)
        document = export_result(output)
        meta["status"] = "complete"
        meta["pipeline_seconds_including_export"] = time.perf_counter() - started
        print(
            "FULL_PARSE_DONE",
            meta["parse_seconds"],
            meta["request_counts"],
            meta["image_outcomes"],
            flush=True,
        )
    except BaseException as exc:
        meta["status"] = "failed"
        meta["error"] = repr(exc)
        (output / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        try:
            if not keep_models:
                shutdown_cached_models()
        finally:
            adapter.restore()
            meta["finished_at"] = now()
            dump(output / "audit" / "regions.json", adapter.regions)
            dump(output / "audit" / "requests.json", adapter.requests)
            dump(output / "audit" / "routes.json", adapter.routes)
            dump(output / "run.json", meta)
            if meta["status"] == "complete":
                document["run"] = {
                    k: v
                    for k, v in meta.items()
                    if k not in {"gpu_samples", "gpu_before", "gpu_after_model_shutdown"}
                }
                dump(output / "document.json", document)
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", choices=["vlm", "standard"], default="vlm")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument(
        "--image-analysis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Analyze image/subfigure content (default: enabled); disable with --no-image-analysis. Layout, tables and formulas remain enabled.",
    )
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["MINERU_LLAMA_CPP_BACKEND"] = "cpu"
    run(
        args.pdf.resolve(),
        args.output.resolve(),
        args.layout,
        device=args.device,
        image_analysis=args.image_analysis,
    )
