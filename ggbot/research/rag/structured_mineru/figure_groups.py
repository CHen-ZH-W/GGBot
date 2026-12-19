"""Retain explicit VLM figure containers while analyzing their children."""

from __future__ import annotations

from contextlib import contextmanager


def coverage(inner, outer):
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    overlap = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0])) * max(
        0, min(inner[3], outer[3]) - max(inner[1], outer[1])
    )
    return overlap / area if area > 0 else 0


def container_members(blocks, members=None):
    """Assign each visual to at most one explicit container, smallest first.

    Equal-area competing containers are ambiguous and raise rather than
    duplicating a child. No group is inferred from caption order or proximity.
    """
    containers = [(i, b) for i, b in enumerate(blocks) if b["type"] == "image_block"]
    candidates = (
        members
        if members is not None
        else [(i, b) for i, b in enumerate(blocks) if b["type"] in {"image", "chart"}]
    )
    groups = {i: [] for i, _ in containers}
    for key, child in candidates:
        parents = sorted(
            ((b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]), i)
            for i, b in containers
            if coverage(child["bbox"], b["bbox"]) >= 0.9
        )
        if not parents:
            continue
        if len(parents) > 1 and abs(parents[0][0] - parents[1][0]) < 1e-9:
            raise ValueError(f"Ambiguous figure containers for child {key}")
        groups[parents[0][1]].append(key)
    return {i: children for i, children in groups.items() if children}


@contextmanager
def analyze_container_children(blocks):
    """Temporarily hide only container roles from the extraction selector.

    A list remains non-extractable, but does not suppress Image Analysis for
    its members. Restore the original objects even if selection raises.
    """
    containers = [b for b in blocks if b["type"] == "image_block"]
    try:
        for block in containers:
            block["type"] = "list"
        yield
    finally:
        for block in containers:
            block["type"] = "image_block"


def collect_groups(page_blocks, regions, page):
    members = [
        (r["id"], r)
        for r in regions
        if r["page"] == page and r["source_type"] in {"image", "chart"}
    ]
    assignments = container_members(page_blocks, members)
    return [
        {
            "id": f"p{page:02d}-figure-group-{index:03d}",
            "page": page,
            "bbox": list(page_blocks[index]["bbox"]),
            "source": "explicit_image_block",
            "child_region_ids": child_ids,
        }
        for index, child_ids in assignments.items()
    ]
