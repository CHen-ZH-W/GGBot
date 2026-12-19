"""Assemble final document blocks before reference linking and serialization."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import html
import json
from pathlib import Path
import re

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

CAPTION = re.compile(r"^\s*(Figure|Fig\.?|Table|图|表)\s*(\d+)\b", re.I)
REFERENCE = re.compile(
    r"(?<!\w)(Figures?|Figs?\.?|Tables?|图|表)\s*(\d+(?:\s*(?:[,，、]|and|to|[-–])\s*\d+)*)(?:\s*\([a-z]\))?",
    re.I,
)
VISUAL = {"image", "chart", "table"}
MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def plain(value):
    if isinstance(value, list):
        return " ".join(
            plain(item.get("content", "")) if isinstance(item, dict) else str(item)
            for item in value
        )
    return BeautifulSoup(str(value or ""), "html.parser").get_text(" ", strip=True)


def safe_html(value):
    text = str(value or "")
    if not re.search(r"<(?:table|sub|sup|span|p|b|i|strong|em|br)\b", text, re.I):
        return html.escape(text)
    soup = BeautifulSoup(text, "html.parser")
    allowed = {
        "table",
        "caption",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "th",
        "td",
        "sub",
        "sup",
        "span",
        "p",
        "b",
        "i",
        "strong",
        "em",
        "br",
    }
    for tag in list(soup.find_all(True)):
        if tag.name is None:
            continue
        if tag.name in {"script", "style", "iframe", "object", "embed"}:
            tag.decompose()
        elif tag.name not in allowed:
            tag.unwrap()
        else:
            tag.attrs = {
                k: v
                for k, v in tag.attrs.items()
                if k in {"rowspan", "colspan"} and str(v).isdigit()
            }
    return str(soup)


def rendered_content(value):
    if re.search(r"^\s*\|.*\|\s*\n\s*\|\s*:?-", value, re.M):
        return safe_html(MARKDOWN.render(value))
    return safe_html(value)


def reference_numbers(expression):
    nums = [int(n) for n in re.findall(r"\d+", expression)]
    if (
        re.fullmatch(r"\d+\s*(?:[-–]|to)\s*\d+", expression, re.I)
        and len(nums) == 2
        and 0 <= nums[1] - nums[0] <= 50
    ):
        return list(range(nums[0], nums[1] + 1))
    return nums


def bbox_iou(a, b):
    if not a or not b:
        return 0
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union > 0 else 0


def table_shape(markup):
    soup = BeautifulSoup(markup, "html.parser")
    occupied = {}
    rows = soup.find_all("tr")
    for row_index, row in enumerate(rows):
        col = 0
        for cell in row.find_all(["td", "th"], recursive=False):
            while (row_index, col) in occupied:
                col += 1
            rowspan = max(1, int(cell.get("rowspan", 1)))
            colspan = max(1, int(cell.get("colspan", 1)))
            for dr in range(rowspan):
                for dc in range(colspan):
                    occupied[(row_index + dr, col + dc)] = cell.get_text(" ", strip=True)
            col += colspan
    row_count = max((r + 1 for r, c in occupied), default=len(rows))
    columns = max((c + 1 for r, c in occupied), default=0)
    return {
        "rows": row_count,
        "columns": columns,
        "grid": [[occupied.get((r, c), "") for c in range(columns)] for r in range(row_count)],
    }


def assemble_document_blocks(middle, physical_blocks):
    """Required parsing stage: join continuations and retain source geometry."""
    from docvortex.options import LatexDelimitersConfig
    from docvortex.schema import MiddleJson
    from docvortex.render._internal.common.planner import build_render_plan
    from docvortex.render._internal.markdown.inline import render_joined_inline_contents

    document = MiddleJson.model_validate(middle)
    physical = {b["id"]: b for b in physical_blocks}
    by_page = defaultdict(list)
    for block in physical_blocks:
        if "." not in block["id"].rsplit("-b", 1)[1]:
            by_page[block["page"] - 1].append(block)
    source_ids = {}
    for page in document.pages:
        # The stock structured renderer preserves top-level block order. Geometry
        # alone is not an identity: two independent blocks can share the same box.
        for block, original in zip(page.blocks, by_page[page.page_idx], strict=True):
            if block.type != original["type"] or list(block.bbox or []) != original["bbox"]:
                raise ValueError("Physical blocks do not match the source document order")
            source_ids[(page.page_idx, block.index)] = original["id"]
            if original.get("caption_candidate_label"):
                # This already-known detached caption is not body continuation.
                block.continues_prev = False

    groups = {}
    absorbed = set()
    for page in build_render_plan(document, include_source_map=True):
        for planned in page:
            if planned.removed or planned.block.type not in {"text", "ref_text"}:
                continue
            ids = [source_ids[(ref.page_idx, ref.block_index)] for ref in planned.sources.refs]
            if len(ids) < 2:
                continue
            if any(physical[i]["type"] != planned.block.type for i in ids):
                raise ValueError("Continuation plan crossed incompatible source types")
            groups[ids[0]] = (
                ids,
                render_joined_inline_contents(planned.text_contents, LatexDelimitersConfig()),
            )
            absorbed.update(ids[1:])

    reading = []
    for original in physical_blocks:
        if original["id"] in absorbed:
            continue
        block = deepcopy(original)
        ids, content = groups.get(original["id"], ([original["id"]], original["content"]))
        block["content"] = content
        block["plain_text"] = plain(content)
        block["html_content"] = rendered_content(content) if isinstance(content, str) else ""
        block["source_block_ids"] = ids
        block["source_pages"] = list(dict.fromkeys(physical[i]["page"] for i in ids))
        block["source_fragments"] = [
            {"block_id": i, "page": physical[i]["page"], "bbox": physical[i]["bbox"]} for i in ids
        ]
        block["continuation_merged"] = len(ids) > 1
        for source_id in ids:
            physical[source_id]["logical_block_id"] = block["id"]
        reading.append(block)
    return reading


def attach_figure_groups(reading, groups, regions, output, tables):
    """Materialize children inside one canonical block per explicit container."""
    by_region = {r["id"]: r for r in regions}
    claimed = set()
    for group in groups:
        matches = [
            b
            for b in reading
            if b["page"] == group["page"]
            and b["type"] in {"image", "chart"}
            and bbox_iou(b["bbox"], group["bbox"]) >= 0.95
        ]
        if len(matches) != 1:
            raise ValueError(f"Figure container must match exactly one output block: {group['id']}")
        parent = matches[0]
        parent["type"] = "figure_group"
        parent["group_source"] = group["source"]
        parent["source_group_id"] = group["id"]
        parent["children"] = []
        for number, region_id in enumerate(group["child_region_ids"], 1):
            if region_id in claimed:
                raise ValueError(f"Duplicate figure child: {region_id}")
            claimed.add(region_id)
            region = by_region[region_id]
            child_id = f"{parent['id']}-child-{number}"
            content = region.get("parsed_content", "")
            if region["status"] != "retained":
                content = ""
            child = {
                "id": child_id,
                "type": region.get("result_type", "image"),
                "parent_id": parent["id"],
                "page": parent["page"],
                "bbox": region["bbox"],
                "source_region_id": region_id,
                "image_source": region["input"],
                "content": content,
                "plain_text": plain(content),
                "html_content": rendered_content(content),
                "caption_from": parent["id"],
                "paragraph_links_from": parent["id"],
                "analysis": {
                    k: region[k]
                    for k in ["source_type", "class", "sub_class", "status", "raw_path", "reason"]
                    if k in region
                },
            }
            if region["status"] == "retained" and region.get("raw_path"):
                raw = (output / region["raw_path"]).read_text()
                child["analysis"]["raw_output"] = raw
                description = re.search(r"<\|caption_start\|>(.*?)<\|caption_end\|>", raw, re.S)
                if description:
                    child["analysis"]["generated_description"] = description.group(1).strip()
            if child["type"] == "table":
                filename = f"tables/{child_id}.html"
                (output / filename).write_text(
                    '<!doctype html><meta charset="utf-8">' + child["html_content"]
                )
                shape = table_shape(content)
                child["table_html"] = filename
                child["table_shape"] = {k: shape[k] for k in ["rows", "columns"]}
                tables.append(
                    {
                        "block_id": child_id,
                        "parent_group_id": parent["id"],
                        "page": parent["page"],
                        "html": filename,
                        **shape,
                    }
                )
            parent["children"].append(child)


def export_result(output):
    """Return and save the canonical document; physical blocks are audit-only."""
    data = json.loads((output / "structured_content.json").read_text())
    middle = json.loads((output / "middle_json.json").read_text())
    original_visual_content = {}
    for page in middle["pages"]:
        for block in page.get("blocks", []):
            if block.get("type") in VISUAL:
                for child in block.get("content", []):
                    if (
                        isinstance(child, dict)
                        and child.get("type") in {"table_body", "chart_body", "image_body"}
                        and isinstance(child.get("content"), str)
                    ):
                        original_visual_content[
                            (page["page_idx"] + 1, tuple(block["bbox"]), block["type"])
                        ] = child["content"]
    run = json.loads((output / "run.json").read_text())
    regions = json.loads((output / "audit/regions.json").read_text())
    prefix = run["source_sha256"][:10]
    flat = []
    targets = defaultdict(list)
    tables = []

    def visit(blocks, page, trail=""):
        for index, block in enumerate(blocks):
            if not isinstance(block, dict):
                continue
            part = f"{trail}.{index}" if trail else str(index)
            original = original_visual_content.get(
                (page, tuple(block.get("bbox", [])), block["type"])
            )
            if original is not None:
                # The stock structured renderer simplifies HTML into Markdown.
                # Use the exact middle-layer body so merged cells survive export.
                block["content"] = original
                block["content_source"] = "middle_json visual body"
            block["id"] = f"{prefix}-p{page:02d}-b{part}"
            block["page"] = page
            block["plain_text"] = plain(block.get("content", ""))
            block["html_content"] = (
                rendered_content(block.get("content", ""))
                if isinstance(block.get("content"), str)
                else ""
            )
            block["paragraph_links"] = []
            block["visual_links"] = []
            captions = block.get("captions", [])
            block["caption_text"] = " ".join(plain(c.get("content", "")) for c in captions)
            if block.get("type") in VISUAL | {"equation"}:
                match = CAPTION.match(block["caption_text"])
                if match:
                    kind = (
                        "table"
                        if match.group(1).lower().startswith("table") or match.group(1) == "表"
                        else "figure"
                    )
                    block["paper_label"] = f"{kind}:{int(match.group(2))}"
                    targets[block["paper_label"]].append(block["id"])
                candidates = [
                    r for r in regions if r["page"] == page and r["source_type"] in VISUAL
                ]
                matched = max(
                    candidates, key=lambda r: bbox_iou(block.get("bbox"), r["bbox"]), default=None
                )
                if matched and bbox_iou(block.get("bbox"), matched["bbox"]) > 0.9:
                    block["analysis"] = {
                        k: matched[k]
                        for k in [
                            "id",
                            "source_type",
                            "class",
                            "sub_class",
                            "status",
                            "reason",
                            "input",
                            "raw_path",
                            "content_characters",
                        ]
                        if k in matched
                    }
                    if matched.get("raw_path") and matched["source_type"] in {"image", "chart"}:
                        raw = (output / matched["raw_path"]).read_text()
                        block["analysis"]["raw_output"] = raw
                        description = re.search(
                            r"<\|caption_start\|>(.*?)<\|caption_end\|>", raw, re.S
                        )
                        if description:
                            block["analysis"]["generated_description"] = description.group(
                                1
                            ).strip()
            if block.get("type") == "table":
                filename = f"tables/{block['id']}.html"
                shape = table_shape(block.get("content", ""))
                block["table_html"] = filename
                block["table_shape"] = {k: shape[k] for k in ["rows", "columns"]}
                title = html.escape(block.get("caption_text") or f"Page {page} table")
                (output / filename).write_text(
                    "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>"
                    + title
                    + "</title><style>body{font:16px/1.6 system-ui;margin:32px;color:#203144}table{border-collapse:collapse}td,th{border:1px solid #bac7d3;padding:6px 10px}caption{margin:12px}</style><h1>"
                    + title
                    + "</h1>"
                    + block["html_content"]
                    + "</html>"
                )
                tables.append(
                    {
                        "block_id": block["id"],
                        "page": page,
                        "paper_label": block.get("paper_label"),
                        "html": filename,
                        **shape,
                    }
                )
            flat.append(block)
            if isinstance(block.get("content"), list):
                visit(block["content"], page, part)

    for page in data["pages"]:
        visit(page.get("blocks", []), page["page_idx"] + 1)
    for block in flat:
        if block.get("type") != "text":
            continue
        candidate = re.match(r"^\s*(Table|Figure)\s+(\d+)\.\s", block["plain_text"], re.I)
        if candidate:
            # Expose detached captions as an upstream issue, not a body reference.
            block["caption_candidate_label"] = (
                f"{candidate.group(1).lower()}:{int(candidate.group(2))}"
            )
    reading = assemble_document_blocks(middle, flat)
    groups_path = output / "audit/figure_groups.json"
    groups = json.loads(groups_path.read_text()) if groups_path.is_file() else []
    attach_figure_groups(reading, groups, regions, output, tables)
    by_id = {b["id"]: b for b in reading}
    references = []
    for block in reading:
        if block.get("type") != "text" or block.get("caption_candidate_label"):
            continue
        text = block["plain_text"]
        for match in REFERENCE.finditer(text):
            kind = (
                "table"
                if match.group(1).lower().startswith("table") or match.group(1) == "表"
                else "figure"
            )
            for number in reference_numbers(match.group(2)):
                label = f"{kind}:{number}"
                target_ids = targets.get(label, [])
                ref = {
                    "paragraph_id": block["id"],
                    "target_label": label,
                    "mention": match.group(0),
                    "start": match.start(),
                    "end": match.end(),
                    "offset_field": "blocks.plain_text",
                    "target_ids": target_ids,
                    "source_block_ids": block["source_block_ids"],
                    "status": "resolved" if target_ids else "unresolved",
                }
                references.append(ref)
                block["visual_links"].append(ref)
                for target in target_ids:
                    if block["id"] not in by_id[target]["paragraph_links"]:
                        by_id[target]["paragraph_links"].append(block["id"])
    for block in flat:
        owner = by_id[block["logical_block_id"]]
        block["paragraph_links"] = owner["paragraph_links"]
        # References and offsets belong to the logical paragraph, not this fragment.
        block.pop("visual_links", None)
    canonical = {
        "schema": "research-document-experiment/v4",
        "source": {
            "filename": Path(run.get("source_pdf", "source.pdf")).name,
            "sha256": run["source_sha256"],
            "pages": run["source_page_count"],
        },
        "run": {
            k: v
            for k, v in run.items()
            if k not in {"gpu_samples", "gpu_before", "gpu_after_model_shutdown"}
        },
        "pages": [{"page_idx": p["page_idx"]} for p in data["pages"]],
        "blocks": reading,
        "references": references,
        "audit": {"physical_blocks": "audit/physical_blocks.json"},
        "summary": {
            "pages": len(data["pages"]),
            "block_counts": dict(Counter(b["type"] for b in reading)),
            "source_block_counts": dict(Counter(b["type"] for b in flat)),
            "references": len(references),
            "resolved_references": sum(r["status"] == "resolved" for r in references),
            "tables": len(tables),
            "blocks": len(reading),
            "source_blocks": len(flat),
            "figure_groups": sum(b["type"] == "figure_group" for b in reading),
            "subfigures": sum(len(b.get("children", [])) for b in reading),
            "merged_paragraphs": sum(b["continuation_merged"] for b in reading),
            "cross_page_paragraphs": sum(
                b["continuation_merged"] and len(b["source_pages"]) > 1 for b in reading
            ),
        },
        "assembly_policy": "Required before references and final output. blocks is the sole content collection, with joined paragraphs and per-fragment provenance. Physical blocks are audit-only. Known detached captions are excluded from continuation merging.",
        "link_policy": "Explicit paragraph references target top-level figures/groups. Children inherit captions and paragraph links by parent ID. Groups require explicit image_block evidence; no caption-order inference.",
        "validation_scope": "Structure, routes and artifact integrity; not proof of all scientific values being correct.",
    }
    (output / "audit").mkdir(exist_ok=True)
    if groups_path.is_file():
        canonical["audit"]["figure_groups"] = "audit/figure_groups.json"
    write_json(
        output / "audit/physical_blocks.json",
        {"schema": "research-document-physical/v1", "pages": data["pages"]},
    )
    write_json(output / "document.json", canonical)
    write_json(output / "references.json", references)
    write_json(output / "tables/index.json", tables)
    write_json(output / "summary.json", canonical["summary"])
    return canonical


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    export_result(parser.parse_args().output)
