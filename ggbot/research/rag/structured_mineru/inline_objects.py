"""Fit source-attributed visual text into the unused part of a body chunk."""

from __future__ import annotations

from dataclasses import dataclass
import re


_LABEL = re.compile(r"^\s*(?:figure|fig\.?|table|tab\.?|图|表)\s*[A-Z]?\d+[a-z]?[.:)\s-]*", re.I)
_STOP_WORDS = frozenset(
    "a an the with of for by at is are as or and on to from in that than between where "
    "which these this using including versus vs each our their respectively".split()
)


@dataclass(frozen=True)
class _Unit:
    field: str
    index: int
    text: str
    mode: str = "whole"


def _readable(text):
    return bool(re.search(r"\w", _LABEL.sub("", text)))


def _units(obj):
    caption = obj["caption"]
    if _readable(caption):
        yield _Unit("caption", 0, caption)
    for field in ("headers", "rows"):
        for i, text in enumerate(obj[field]):
            if _readable(text):
                yield _Unit(field, i, text)


def _excerpt(unit, fits, clip, size):
    # Only examine cuts within the token ceiling. Use original character
    # boundaries so a tokenizer cutoff never becomes a cut inside a word/number.
    limit = len(clip(unit.text, size + 1))
    clauses, phrases = [], []
    for match in re.finditer(r"\s+|(?<=[。！？；，：])(?=\S)", unit.text[:limit]):
        end = match.start()
        head = unit.text[:end]
        if not _readable(head):
            continue
        if head.endswith((".", "?", "!", ";", ":", ",", "。", "！", "？", "；", "，", "：")):
            if not re.search(r"\b(?:fig|tab|eq|e\.g|i\.e|et al)\.$", head, re.I):
                clauses.append(end)
            continue
        words = re.findall(r"[^\W\d_]+", _LABEL.sub("", head).lower())
        if (
            len([w for w in words if w not in _STOP_WORDS]) >= 2
            and words[-1] not in _STOP_WORDS
            and head[-1].isalpha()
            and unit.text[match.end():match.end()+1].isalpha()
        ):
            phrases.append(end)
    for ends, mode in ((clauses, "clause"), (phrases, "phrase")):
        for end in reversed(ends):
            part = _Unit(unit.field, unit.index, unit.text[:end], mode)
            if fits(part):
                return part
    return None


def _with_label(obj, units):
    if units and units[0].field != "caption" and obj["label"]:
        return [_Unit("label", 0, obj["label"]), *units]
    return units


def _select(obj, units, fits, clip, size):
    if fits(units):
        return units
    selected = []
    missing_header = False
    for unit in units:
        if unit.field == "rows" and missing_header:
            break
        if fits([*selected, unit]):
            selected.append(unit)
        elif unit.field == "headers":
            missing_header = True
        elif unit.field == "caption" or obj["type"] != "table":
            part = _excerpt(unit, lambda p: fits([*selected, p]), clip, size)
            if part:
                selected.append(part)
    return selected


def append_inline_objects(body, targets, objects, size, count, clip):
    """Return body-first text, attached IDs, and half-open source/chunk character ranges."""
    room = size - count(body)
    if room <= 0 or not targets:
        return body, [], []
    offered = {oid: list(_units(objects[oid])) for oid in targets}
    active = [oid for oid, units in offered.items() if units]
    if not active:
        return body, [], []
    selected = {oid: [] for oid in active}

    def render(parts):
        return "\n".join([body, *(unit.text for units in parts.values() for unit in units)])

    # Give every target an initial share, then give unused space to as-yet
    # unrepresented objects first. Rendering always preserves citation order.
    limits = (room // len(active), size) if len(active) > 1 else (size,)
    for limit in limits:
        for oid in sorted(active, key=lambda key: bool(selected[key])):
            obj = objects[oid]

            def fits(units):
                labeled = _with_label(obj, units)
                if limit < size and count("\n".join(u.text for u in labeled)) > limit:
                    return False
                return count(render({**selected, oid: labeled})) <= size

            selected[oid] = _with_label(obj, _select(obj, offered[oid], fits, clip, size))

    inline_objects, inline_spans = [], []
    offset = len(body)
    for oid, units in selected.items():
        if units:
            inline_objects.append(oid)
        for unit in units:
            start = offset + 1
            offset = start + len(unit.text)
            inline_spans.append(dict(
                object=oid, field=unit.field, index=unit.index, source_lo=0,
                source_hi=len(unit.text), lo=start, hi=offset, pages=objects[oid]["pages"],
                mode=unit.mode,
            ))
    return render(selected), inline_objects, inline_spans


def locate_markdown_fields(spans, objects, blocks, source_range):
    """Resolve returned object fields against their original Markdown locations."""
    for span in spans:
        obj = objects[span["object"]]
        locations = obj["source_fields"].get(span["field"], [])
        if span["index"] >= len(locations) or not locations[span["index"]]:
            # Generated descriptions and canonical labels may have no source field.
            # Their object remains addressable via the original Markdown block.
            continue
        location = locations[span["index"]]
        block = blocks[obj["id"]]
        raw = block["plain_text"]
        lo = location["start_offset"] - block["start_offset"]
        hi = location["end_offset"] - block["start_offset"]
        field = obj[span["field"]]
        value = field[span["index"]] if isinstance(field, list) else field
        if 0 <= lo <= hi <= len(raw) and raw[lo:hi] == value:
            span["source_range"] = dict(
                precision="exact",
                **source_range(block, lo + span["source_lo"], lo + span["source_hi"]),
            )
        else:
            # A projected table row can decode escapes or omit its pipe borders.
            span["source_range"] = dict(precision="field", **location)
