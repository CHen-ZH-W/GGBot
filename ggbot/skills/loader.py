"""Skill loader — scans SKILL.md files and manages skill knowledge.

Skills are reusable operation manuals stored as Markdown files with
YAML frontmatter.  The loader scans a skills directory, parses
metadata (name, description, when_to_use), and provides a compact
summary for injection into the system prompt.  Agents can then call
the ``skill_load`` tool to fetch the full content of any skill on
demand.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SkillSpec
# ---------------------------------------------------------------------------


@dataclass
class SkillSpec:
    """Parsed metadata for a single skill."""

    name: str
    description: str
    path: Path
    when_to_use: str | None = None

    # Cached content after first load
    _content: str | None = field(default=None, repr=False, init=False)


# ---------------------------------------------------------------------------
# SkillLoader
# ---------------------------------------------------------------------------


class SkillLoader:
    """Discover and manage skills from a directory tree.

    Skills are discovered by scanning for ``SKILL.md`` files.  Each is
    parsed for YAML frontmatter (``name`` and ``description`` are
    required; ``when_to_use`` is optional).  The loader produces a
    concise text summary suitable for injection into the LLM system
    prompt and can return the full Markdown content for any named skill.
    """

    def __init__(self, skills_dir: Path) -> None:
        self._dir = skills_dir
        self._skills: dict[str, SkillSpec] = {}
        self._scanned = False

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def scan(self) -> None:
        """Scan the skills directory for ``SKILL.md`` files."""
        self._skills.clear()
        if not self._dir.is_dir():
            logger.debug("Skills directory %s does not exist", self._dir)
            self._scanned = True
            return

        for md_path in sorted(self._dir.rglob("SKILL.md")):
            try:
                spec = _parse_skill_md(md_path)
                if spec.name in self._skills:
                    logger.warning("Duplicate skill name '%s' in %s — overwriting", spec.name, md_path)
                self._skills[spec.name] = spec
                logger.debug("Loaded skill: %s — %s", spec.name, spec.description[:60])
            except Exception:
                logger.exception("Failed to parse skill %s", md_path)

        self._scanned = True
        logger.info("Loaded %d skills from %s", len(self._skills), self._dir)

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    @property
    def summary(self) -> str:
        """Compact summary text for injection into the system prompt."""
        if not self._scanned:
            self.scan()
        if not self._skills:
            return ""
        lines = ["Available skills (use skill_load to get full details):"]
        for name, spec in sorted(self._skills.items()):
            lines.append(f"- **{name}**: {spec.description}")
        return "\n".join(lines)

    def list_skills(self) -> list[str]:
        """Return the sorted list of known skill names."""
        if not self._scanned:
            self.scan()
        return sorted(self._skills.keys())

    def load_skill(self, name: str) -> str | None:
        """Return the full Markdown content of a skill, or None.

        The content is cached after the first read.
        """
        if not self._scanned:
            self.scan()
        spec = self._skills.get(name)
        if spec is None:
            return None
        if spec._content is None:
            try:
                spec._content = spec.path.read_text(encoding="utf-8")
            except OSError as e:
                logger.error("Failed to read skill %s: %s", spec.name, e)
                return None
        return spec._content


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_YAML_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_FRONTMATTER_LINE = re.compile(r"^(\w[\w_-]*)\s*:\s*(.*?)\s*$")


def _parse_frontmatter(raw: str) -> dict[str, str]:
    """Parse simple YAML frontmatter (flat key: value lines only)."""
    result: dict[str, str] = {}
    for line in raw.strip().split("\n"):
        m = _FRONTMATTER_LINE.match(line)
        if m:
            key, value = m.group(1), m.group(2)
            # Strip optional surrounding quotes
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            result[key] = value
    return result


def _parse_skill_md(path: Path) -> SkillSpec:
    """Parse a SKILL.md file and return a SkillSpec.

    Expects YAML frontmatter with at least ``name`` and ``description``.
    """
    text = path.read_text(encoding="utf-8")
    m = _YAML_RE.match(text)
    if not m:
        raise ValueError(f"No YAML frontmatter found in {path}")
    meta = _parse_frontmatter(m.group(1))
    name = str(meta.get("name", "")).strip()
    description = str(meta.get("description", "")).strip()
    if not name or not description:
        raise ValueError(f"Skill {path} missing required 'name' or 'description'")
    when_to_use = meta.get("when_to_use")
    if when_to_use is not None:
        when_to_use = str(when_to_use).strip() or None
    return SkillSpec(name=name, description=description, path=path, when_to_use=when_to_use)
