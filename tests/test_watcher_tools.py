"""Watcher language handling and observable source failures."""

import asyncio
from types import SimpleNamespace

import pytest

from ggbot.research.watcher.dedup import WatcherDedup
from ggbot.research.watcher.digest import DigestGenerator
from ggbot.research.watcher.scorer import RelevanceScorer
from ggbot.research.watcher.sources import ArxivSource, GitHubSource, RSSSource, WatchItem
from ggbot.research.watcher.store import WatcherStore
from ggbot.research.watcher.tools import WatcherFetchTool
from ggbot.tools.base import ToolContext


def test_chinese_terms_match_sentences_without_latin_substring_false_matches():
    scorer = RelevanceScorer(SimpleNamespace(interests=["机器学习"], keywords=["图神经网络", "rag"], dislikes=["广告"]))
    score, reason = scorer.score(WatchItem("a", "面向机器学习的图神经网络研究"))
    assert score == 0.5
    assert "机器学习" in reason and "图神经网络" in reason
    assert scorer.score(WatchItem("b", "fragmentation"))[0] == 0
    assert scorer.score(WatchItem("c", "机器学习广告"))[0] == 0


def test_chinese_dedup_keeps_distinct_titles_and_deduplicates_within_batch(tmp_path):
    dedup = WatcherDedup(tmp_path)
    a = WatchItem("a", "机器学习论文")
    b = WatchItem("b", "图神经网络论文")
    assert dedup.deduplicate([a, b, a]) == [a, b]
    dedup.mark_seen(a)
    assert dedup.deduplicate([a, b]) == [b]


class Source:
    def __init__(self, name, *, items=(), fail=False):
        self.name, self.items, self.fail = name, list(items), fail

    async def fetch(self):
        if self.fail:
            raise RuntimeError("unavailable")
        return self.items


@pytest.mark.parametrize("all_failed", [True, False])
def test_fetch_distinguishes_failure_from_empty_success(tmp_path, all_failed):
    sources = [Source("broken", fail=True), Source("other", fail=all_failed)]
    profile = SimpleNamespace(interests=[], keywords=[], dislikes=[])
    tool = WatcherFetchTool(sources, WatcherStore(tmp_path), WatcherDedup(tmp_path),
                            RelevanceScorer(profile), DigestGenerator(tmp_path))
    result = asyncio.run(tool.execute({}, ToolContext(workspace=tmp_path, channel="test", session_key="test:one")))
    assert result.is_error == all_failed
    assert "broken" in result.output
    assert "failed" in result.output.lower()
    if not all_failed:
        assert "successfully checked" in result.output


@pytest.mark.parametrize("source", [ArxivSource(), RSSSource("rss", "https://example.invalid"), GitHubSource("gh", "x", "y")])
def test_source_adapters_propagate_transport_failures(monkeypatch, source):
    import httpx

    async def fail(*args, **kwargs):
        raise httpx.ConnectError("unavailable")

    monkeypatch.setattr(httpx.AsyncClient, "get", fail)
    with pytest.raises(httpx.ConnectError):
        asyncio.run(source.fetch())


def test_failed_store_write_does_not_suppress_retry(tmp_path, monkeypatch):
    import ggbot.research.watcher.store as store_module

    store, dedup = WatcherStore(tmp_path), WatcherDedup(tmp_path)
    item = WatchItem("one", "A source item")
    profile = SimpleNamespace(interests=[], keywords=[], dislikes=[])
    tool = WatcherFetchTool([Source("source", items=[item])], store, dedup,
                           RelevanceScorer(profile), DigestGenerator(tmp_path))
    context = ToolContext(workspace=tmp_path, channel="test", session_key="test:one")
    original = store_module.atomic_write

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(store_module, "atomic_write", fail)
    with pytest.raises(OSError, match="disk full"):
        asyncio.run(tool.execute({}, context))
    assert store.get_items() == []
    assert dedup.is_duplicate(item) is False
    monkeypatch.setattr(store_module, "atomic_write", original)
    result = asyncio.run(tool.execute({}, context))
    assert not result.is_error
    assert [entry.item_id for entry in WatcherStore(tmp_path).get_items()] == ["one"]
    assert dedup.is_duplicate(item)


def test_same_day_digest_survives_duplicate_fetch_restart_and_status_changes(tmp_path):
    from datetime import UTC, datetime
    from ggbot.research.watcher.tools import WatcherCreateDigestTool

    day = datetime.now(UTC).date().isoformat()
    store = WatcherStore(tmp_path)
    yesterday = WatchItem("old", "Only yesterday")
    store.add_items([yesterday], discovered_on="2000-01-01")
    first = WatchItem("a", "First study", url="https://example.org/a")
    second = WatchItem("b", "Second study", url="https://example.org/b")
    profile = SimpleNamespace(interests=[], keywords=[], dislikes=[])
    scorer = RelevanceScorer(profile)
    generator = DigestGenerator(tmp_path)
    ctx = ToolContext(workspace=tmp_path)

    def fetch(items):
        tool = WatcherFetchTool([Source("feed", items=items)], WatcherStore(tmp_path), WatcherDedup(tmp_path), scorer, generator)
        assert not asyncio.run(tool.execute({}, ctx)).is_error

    fetch([first])
    store.review("a", "accept")
    path = tmp_path / "research/watcher/digests" / f"{day}.md"
    original = path.read_bytes()
    fetch([first])
    assert path.read_bytes() == original
    fetch([first, second])
    daily = path.read_text()
    assert "**Total**: 2" in daily and first.title in daily and second.title in daily
    assert yesterday.title not in daily
    # A daily file from a previous install identifies items whose JSONL rows lack a discovery date.
    import json
    records = tmp_path / "research/watcher/items.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    for row in rows:
        if row["item"]["item_id"] == first.item_id:
            row.pop("discovered_on")
    records.write_text("".join(json.dumps(row) + "\n" for row in rows))
    fetch([first])
    assert path.read_text() == daily
    manual = WatcherCreateDigestTool(store, scorer, generator)
    generated = asyncio.run(manual.execute({"date": "2000-01-01"}, ctx))
    assert yesterday.title in generated.output and first.title not in generated.output


def test_retry_failed_watcher_url_indexes_the_same_paper(tmp_path, monkeypatch):
    from ggbot.research.papers.store import PaperStore
    from ggbot.research.rag.client import RAGClient
    from ggbot.research.watcher.tools import WatcherIngestTool

    papers = PaperStore(tmp_path)
    rag = RAGClient(workspace=tmp_path)
    store = WatcherStore(tmp_path, paper_store=papers, rag_client=rag)
    store.add_items([WatchItem("a", "A study", url="https://example.org/a")])
    tool = WatcherIngestTool(store)
    calls = []

    async def download(url, directory, *, research=None):
        calls.append(url)
        if len(calls) == 1:
            raise OSError("source unavailable")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "remote-a.md"
        path.write_text("# A study\n\nConfirmed orchard passage.")
        return path

    monkeypatch.setattr("ggbot.research.papers.ingest.download_paper_source", download)
    ctx = ToolContext(workspace=tmp_path)
    first = asyncio.run(tool.execute({"item_id": "a"}, ctx))
    assert first.is_error and "metadata_only" in first.output and "source unavailable" in first.output
    paper_id = papers.list()[0].paper_id
    second = asyncio.run(tool.execute({"item_id": "a"}, ctx))
    assert not second.is_error and "indexed=True" in second.output
    assert papers.count() == 1 and papers.get(paper_id).pdf_path
    assert [hit.document_id for hit in asyncio.run(rag.search("orchard", mode="bm25"))] == [paper_id]


def test_running_watcher_uses_updated_profile_terms():
    profile = SimpleNamespace(interests=[], keywords=[], dislikes=[])
    scorer = RelevanceScorer(profile)
    article = WatchItem("a", "Efficient multimodal retrieval")
    assert scorer.score(article)[0] == 0
    profile.keywords.append("retrieval")
    assert scorer.score(article)[0] > 0
    profile.keywords.clear()
    assert scorer.score(article)[0] == 0
