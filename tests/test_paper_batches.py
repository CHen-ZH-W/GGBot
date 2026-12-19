"""Paper batch import, remote sources and retry behavior."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import ggbot.research.papers.batch as batch_module
from ggbot.bus.events import ChatResponse
from ggbot.research.papers import Paper
from ggbot.research.papers import sources as source_module
from ggbot.research.papers.article_markdown import _html_to_markdown_document
from ggbot.research.papers.batch import PaperBatchIngestService
from ggbot.research.papers.ingest import PaperMetadataEnricher
from ggbot.research.papers.store import PaperStore
from ggbot.research.papers.tools import PaperIngestTool, PaperBatchStatusTool
from ggbot.research.rag.client import RAGClient
from ggbot.tools.base import ToolContext
from tests.paper_provider_fakes import SlowTrackingChatProvider, StaticChatProvider


def test_paper_batch_ingest_tool_returns_compact_batch_summary(tmp_path: Path):
    source_one = tmp_path / "first.md"
    source_two = tmp_path / "second.md"
    source_one.write_text("# First Batch Tool Paper\n\nBatch import retrieval text.", encoding="utf-8")
    source_two.write_text("# Second Batch Tool Paper\n\nBatch import memory text.", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    batch_collection = paper_store.create_collection("batch-tools")
    rag_client = RAGClient(workspace=tmp_path)
    completions: list[dict[str, Any]] = []

    async def on_completion(job: dict[str, Any]) -> bool:
        completions.append(job)
        return True

    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=rag_client,
        completion_callback=on_completion,
    )
    ingest_tool = PaperIngestTool(paper_store, rag_client, batch_service=batch_service)
    status_tool = PaperBatchStatusTool(paper_store, rag_client, batch_service=batch_service)
    batch_properties = ingest_tool.parameters["properties"]
    assert "collection" not in batch_properties
    assert "collection_id" not in ingest_tool.parameters["then"]["propertyNames"]["enum"]
    assert "tags" not in ingest_tool.parameters["then"]["propertyNames"]["enum"]
    assert "collection_id" in batch_properties["sources"]["items"]["properties"]

    async def _run():
        ctx = ToolContext(
            workspace=tmp_path,
            channel="webui",
            session_key="webui:batch-chat",
        )
        rejected = await ingest_tool.execute(
            {
                "sources": [{"source_path": str(source_one)}],
                "collection_id": batch_collection["collection_id"],
            },
            ctx,
        )
        rejected_tags = await ingest_tool.execute(
            {
                "sources": [
                    {
                        "source_path": str(source_one),
                        "title": "First Batch Tool Paper",
                        "collection_id": batch_collection["collection_id"],
                    },
                    {
                        "source_path": str(source_two),
                        "title": "Second Batch Tool Paper",
                        "collection_id": batch_collection["collection_id"],
                    },
                ],
                "tags": ["batch"],
            },
            ctx,
        )
        result = await ingest_tool.execute(
            {
                "sources": [
                    {
                        "source_path": str(source_one),
                        "title": "First Batch Tool Paper",
                        "collection_id": batch_collection["collection_id"],
                    },
                    {
                        "source_path": str(source_two),
                        "title": "Second Batch Tool Paper",
                        "collection_id": batch_collection["collection_id"],
                    },
                ],
                "metadata_model": False,
            },
            ctx,
        )
        batch_id = result.output.split("Batch ID: ", 1)[1].split(".", 1)[0]
        status = None
        for _ in range(30):
            status = await status_tool.execute({"batch_id": batch_id}, ctx)
            if "completed" in status.output:
                break
            await asyncio.sleep(0.02)
        await batch_service.run_batch(batch_id)
        return rejected, rejected_tags, result, status

    rejected, rejected_tags, result, status = asyncio.run(_run())

    assert rejected.is_error
    assert "Batch-level collection binding is not supported" in rejected.output
    assert rejected_tags.is_error
    assert "each paper must be classified from its own content" in rejected_tags.output
    assert not result.is_error
    assert "Paper batch queued: 2 item(s)." in result.output
    assert "continuing in the background" in result.output
    assert "completion summary will be posted here automatically" in result.output
    assert "First Batch Tool Paper" not in result.output
    assert status is not None
    assert "imported=2" in status.output
    assert paper_store.count() == 2
    assert len(completions) == 1
    assert completions[0]["origin"] == {
        "session_key": "webui:batch-chat",
        "channel": "webui",
    }
    public_job = batch_service.get_status(completions[0]["batch_id"])
    assert public_job is not None
    assert "origin" not in public_job


def test_paper_batch_ingest_accepts_html_article_urls(tmp_path: Path, monkeypatch):
    html_by_url = {
        "https://example.com/engineering/one": (
            "<html><head><title>First HTML Article</title></head><body>"
            "<article><h1>First HTML Article</h1><p>Agent batch import text.</p></article>"
            "</body></html>"
        ),
        "https://example.com/engineering/two": (
            "<html><head><title>Second HTML Article</title></head><body>"
            "<article><h1>Second HTML Article</h1><p>Watcher monitor import text.</p></article>"
            "</body></html>"
        ),
    }

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=html_by_url[url],
                request=httpx.Request("GET", url),
            )

        async def send(self, request: httpx.Request) -> httpx.Response:
            return await self.get(str(request.url))

    monkeypatch.setattr(source_module, "_is_blocked_host", lambda url: False)
    monkeypatch.setattr(source_module.httpx, "AsyncClient", FakeAsyncClient)

    paper_store = PaperStore(tmp_path)
    html_collection = paper_store.create_collection("html-batch")
    rag_client = RAGClient(workspace=tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=rag_client,
    )
    ingest_tool = PaperIngestTool(paper_store, rag_client, batch_service=batch_service)
    status_tool = PaperBatchStatusTool(paper_store, rag_client, batch_service=batch_service)

    async def _run():
        ctx = ToolContext(workspace=tmp_path)
        result = await ingest_tool.execute(
            {
                "sources": [
                    {
                        "source_url": "https://example.com/engineering/one",
                        "collection_id": html_collection["collection_id"],
                    },
                    {
                        "source_url": "https://example.com/engineering/two",
                        "collection_id": html_collection["collection_id"],
                    },
                ],
                "metadata_model": False,
            },
            ctx,
        )
        batch_id = result.output.split("Batch ID: ", 1)[1].split(".", 1)[0]
        # HTML captures can start a separate document interpreter per item.
        async with asyncio.timeout(60):
            while batch_service.get_status(batch_id)["status"] in {"queued", "running"}:
                await asyncio.sleep(0.05)
        return result, await status_tool.execute({"batch_id": batch_id}, ctx)

    result, status = asyncio.run(_run())
    papers = paper_store.list(collection="html-batch")

    assert not result.is_error
    assert status is not None
    assert "completed" in status.output
    assert "imported=2" in status.output
    assert "failed=0" in status.output
    assert {paper.title for paper in papers} == {"First HTML Article", "Second HTML Article"}
    assert all(Path(paper.pdf_path).suffix == ".md" for paper in papers)
    assert any(
        "Agent batch import text" in Path(paper.pdf_path).read_text(encoding="utf-8")
        for paper in papers
    )


def test_download_paper_source_retries_transient_proxy_connection_failure(
    tmp_path: Path,
    monkeypatch,
):
    url = "https://example.com/engineering/transient"
    calls = 0

    class FlakyAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FlakyAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, request_url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            nonlocal calls
            calls += 1
            request = httpx.Request("GET", request_url)
            if calls < 3:
                raise httpx.ConnectError("", request=request)
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text="<html><head><title>Recovered Article</title></head>"
                "<body><article><h1>Recovered Article</h1><p>Body.</p></article></body></html>",
                request=request,
            )

        async def send(self, request: httpx.Request) -> httpx.Response:
            raise AssertionError("redirect not expected")

    monkeypatch.setattr(source_module, "_is_blocked_host", lambda request_url: False)
    monkeypatch.setattr(source_module, "_PAPER_DOWNLOAD_RETRY_DELAYS", (0.0, 0.0))
    monkeypatch.setattr(source_module.httpx, "AsyncClient", FlakyAsyncClient)

    downloaded = asyncio.run(source_module.download_paper_source(url, tmp_path))

    assert calls == 3
    assert downloaded.suffix == ".md"
    assert "# Recovered Article" in downloaded.read_text(encoding="utf-8")


def test_download_paper_source_reports_empty_proxy_connection_error(
    tmp_path: Path,
    monkeypatch,
):
    url = "https://example.com/engineering/unreachable"
    calls = 0

    class FailingAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FailingAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, request_url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ConnectError("", request=httpx.Request("GET", request_url))

        async def send(self, request: httpx.Request) -> httpx.Response:
            raise AssertionError("redirect not expected")

    monkeypatch.setattr(source_module, "_is_blocked_host", lambda request_url: False)
    monkeypatch.setattr(source_module, "_PAPER_DOWNLOAD_RETRY_DELAYS", (0.0, 0.0))
    monkeypatch.setattr(source_module.httpx, "AsyncClient", FailingAsyncClient)

    with pytest.raises(source_module.PaperSourceDownloadError) as error:
        asyncio.run(source_module.download_paper_source(url, tmp_path))

    assert calls == 3
    assert url in str(error.value)
    assert "ConnectError" in str(error.value)
    assert "HTTPS proxy" in str(error.value)


def test_html_article_conversion_preserves_markdown_structure():
    converted = _html_to_markdown_document(
        """
        <html>
          <head><title>Structured Agent Article</title></head>
          <body>
            <nav>Home Pricing Sign in</nav>
            <main>
              <section><p>Published Mar 25, 2026</p></section>
              <article>
                <header>
                  <h1>Structured Agent Article</h1>
                  <p>By Ada Example</p>
                </header>
                <p>An <strong>important</strong> result with
                  <a href="/research/result">supporting evidence</a>.</p>
                <h2><div>Key findings</div></h2>
                <ul><li>Preserves lists</li><li>Keeps structure</li></ul>
                <blockquote><p>Readable imports matter.</p></blockquote>
                <pre><code class="language-python">print("hello")
print("world")</code></pre>
                <figure>
                  <img src="/images/chart.png" alt="Evaluation chart">
                  <figcaption>Evaluation results</figcaption>
                </figure>
                <table>
                  <thead><tr><th>Mode</th><th>Score</th></tr></thead>
                  <tbody><tr><td>Auto</td><td>92</td></tr></tbody>
                </table>
              </article>
            </main>
            <aside class="related">Related posts</aside>
            <footer>Copyright</footer>
          </body>
        </html>
        """,
        source_url="https://example.com/engineering/structured",
    )

    assert converted.count("# Structured Agent Article") == 1
    assert (
        "Source: [https://example.com/engineering/structured]"
        "(https://example.com/engineering/structured)"
    ) in converted
    assert "An **important** result with [supporting evidence]" in converted
    assert "(https://example.com/research/result)" in converted
    assert "Published Mar 25, 2026" in converted
    assert "## Key findings" in converted
    assert "- Preserves lists\n- Keeps structure" in converted
    assert "> Readable imports matter." in converted
    assert '```python\nprint("hello")\nprint("world")\n```' in converted
    assert "![Evaluation chart](https://example.com/images/chart.png)" in converted
    assert "*Evaluation results*" in converted
    assert "| Mode | Score |" in converted
    assert "| Auto | 92 |" in converted
    assert "Home Pricing Sign in" not in converted
    assert "Related posts" not in converted
    assert "Copyright" not in converted


def test_paper_batch_limits_metadata_model_concurrency(tmp_path: Path):
    sources = []
    for index in range(3):
        source = tmp_path / f"metadata-limited-{index}.md"
        source.write_text(f"# Metadata Limited {index}\n\nBatch metadata test.", encoding="utf-8")
        sources.append({"source_path": str(source), "title": f"Metadata Limited {index}"})
    provider = SlowTrackingChatProvider()
    paper_store = PaperStore(tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
        metadata_enricher=PaperMetadataEnricher(provider),
        prepare_concurrency=3,
        metadata_concurrency=1,
        index_concurrency=1,
    )

    async def _run():
        job = batch_service.create_batch(
            sources,
            options={"metadata_model": True, "index_rag": False},
            start=False,
        )
        return await batch_service.run_batch(job["batch_id"])

    result = asyncio.run(_run())

    assert result is not None
    assert result["status"] == "completed"
    assert paper_store.count() == 3
    assert provider.calls == 3
    assert provider.max_active == 1


def test_paper_batch_derives_tags_independently_from_each_item_content(tmp_path: Path):
    retrieval_source = tmp_path / "retrieval.md"
    watcher_source = tmp_path / "watcher.md"
    retrieval_source.write_text(
        "# Retrieval Routes\n\nBM25 hybrid retrieval and reranking evaluation.",
        encoding="utf-8",
    )
    watcher_source.write_text(
        "# Watcher Scheduling\n\nCron monitoring, missed-run recovery, and durable reports.",
        encoding="utf-8",
    )

    class ContentAwareMetadataProvider:
        async def chat(self, messages: list[Any], **kwargs: Any) -> ChatResponse:
            item_input = messages[-1].content
            tags = (
                ["hybrid-retrieval", "reranking"]
                if "BM25 hybrid retrieval" in item_input
                else ["cron-monitoring", "run-recovery"]
            )
            return ChatResponse(
                content=json.dumps(
                    {
                        "title": "",
                        "authors": [],
                        "venue": "",
                        "year": None,
                        "arxiv_id": "",
                        "doi": "",
                        "tags": tags,
                        "source_type": "paper",
                        "evidence_type": "",
                        "authority_level": "unknown",
                        "organization": "",
                        "version": "",
                        "published_at": "",
                        "implementation_status": "",
                        "topic_tags": [],
                        "tech_stack": [],
                    }
                )
            )

    paper_store = PaperStore(tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
        metadata_enricher=PaperMetadataEnricher(ContentAwareMetadataProvider()),
        metadata_concurrency=1,
    )

    async def run() -> None:
        job = batch_service.create_batch(
            [
                {"source_path": str(retrieval_source)},
                {"source_path": str(watcher_source)},
            ],
            options={"metadata_model": True, "index_rag": False},
            start=False,
        )
        result = await batch_service.run_batch(job["batch_id"])
        assert result is not None
        assert result["status"] == "completed"

    asyncio.run(run())

    tags_by_title = {paper.title: paper.tags for paper in paper_store.list()}
    assert tags_by_title == {
        "Retrieval Routes": ["hybrid-retrieval", "reranking"],
        "Watcher Scheduling": ["cron-monitoring", "run-recovery"],
    }


def test_paper_batch_retries_transient_item_failure(tmp_path: Path, monkeypatch):
    source = tmp_path / "transient.md"
    source.write_text("# Transient Batch Paper\n\nRetry the shared ingest path.", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
    )
    real_ingest = batch_module.ingest_paper
    calls = 0

    async def flaky_ingest(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("temporary source read failure")
        return await real_ingest(**kwargs)

    monkeypatch.setattr(batch_module, "ingest_paper", flaky_ingest)

    async def _run():
        job = batch_service.create_batch(
            [{"source_path": str(source), "source_filename": source.name}],
            options={"metadata_model": False, "index_rag": False},
            start=False,
        )
        return await batch_service.run_batch(job["batch_id"])

    result = asyncio.run(_run())

    assert result is not None
    assert result["status"] == "completed"
    assert result["summary"]["imported"] == 1
    assert result["items"][0]["attempts"] == 2
    assert calls == 2


def test_paper_batch_keeps_import_when_metadata_json_is_unusable(tmp_path: Path):
    source = tmp_path / "metadata-json-fallback.md"
    source.write_text(
        "# Metadata JSON Fallback\n\nThe deterministic parser remains available.",
        encoding="utf-8",
    )
    paper_store = PaperStore(tmp_path)
    provider = StaticChatProvider("this is not JSON")
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
        metadata_enricher=PaperMetadataEnricher(provider),
    )

    async def _run():
        job = batch_service.create_batch(
            [{"source_path": str(source), "source_filename": source.name}],
            options={"metadata_model": True, "index_rag": False},
            start=False,
        )
        return await batch_service.run_batch(job["batch_id"])

    result = asyncio.run(_run())
    paper = paper_store.list()[0]

    assert result is not None
    assert result["status"] == "completed"
    assert result["summary"]["imported"] == 1
    assert paper.title == "Metadata JSON Fallback"
    assert paper.extra["metadata_parse_method"] == "heuristic"
    assert paper.extra["metadata_model_error"] == (
        "metadata model returned unusable structured output after one repair"
    )
    assert len(provider.calls) == 2


def test_paper_batch_status_exposes_failed_source_and_error(tmp_path: Path):
    missing = tmp_path / "missing-paper.pdf"
    paper_store = PaperStore(tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
    )
    status_tool = PaperBatchStatusTool(
        paper_store,
        batch_service=batch_service,
    )

    async def _run():
        job = batch_service.create_batch(
            [{"source_path": str(missing), "source_filename": missing.name}],
            options={"metadata_model": False, "index_rag": False},
            start=False,
        )
        await batch_service.run_batch(job["batch_id"])
        return await status_tool.execute(
            {"batch_id": job["batch_id"]},
            ToolContext(workspace=tmp_path),
        )

    status = asyncio.run(_run())

    assert "failed=1" in status.output
    assert "missing-paper.pdf" in status.output
    assert "Paper file not found" in status.output
    assert "alternate URL" in status.output


def test_paper_batch_status_preserves_empty_exception_type(tmp_path: Path, monkeypatch):
    url = "https://example.com/engineering/unreachable"
    paper_store = PaperStore(tmp_path)
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
    )
    status_tool = PaperBatchStatusTool(
        paper_store,
        batch_service=batch_service,
    )

    async def failing_ingest(**kwargs):
        raise httpx.ConnectError("", request=httpx.Request("GET", url))

    monkeypatch.setattr(batch_module, "ingest_paper", failing_ingest)
    monkeypatch.setattr(batch_module, "_BATCH_ITEM_RETRY_DELAY_SECONDS", 0.0)

    async def _run():
        job = batch_service.create_batch(
            [{"source_url": url}],
            options={"metadata_model": False, "index_rag": False},
            start=False,
        )
        result = await batch_service.run_batch(job["batch_id"])
        status = await status_tool.execute(
            {"batch_id": job["batch_id"]},
            ToolContext(workspace=tmp_path),
        )
        return result, status

    result, status = asyncio.run(_run())

    assert result is not None
    assert result["items"][0]["attempts"] == 2
    assert result["items"][0]["error"] == "ConnectError"
    assert url in status.output
    assert "ConnectError" in status.output
    assert "unknown error" not in status.output


def test_paper_batch_status_shows_duplicate_source_and_reason(tmp_path: Path):
    source = tmp_path / "duplicate.md"
    source.write_text("# Duplicate source\n", encoding="utf-8")
    paper_store = PaperStore(tmp_path)
    paper_store.add(
        Paper(
            paper_id="existing-paper",
            title="Existing article",
            source_url="https://example.com/existing",
            pdf_path=str(source),
        )
    )
    batch_service = PaperBatchIngestService(
        workspace=tmp_path,
        paper_store=paper_store,
        rag_client=None,
    )
    status_tool = PaperBatchStatusTool(
        paper_store,
        batch_service=batch_service,
    )

    async def _run():
        job = batch_service.create_batch(
            [{
                "source_path": str(source),
                "source_url": "https://example.com/existing",
            }],
            options={"metadata_model": False, "index_rag": False},
            start=False,
        )
        await batch_service.run_batch(job["batch_id"])
        status = await status_tool.execute(
            {"batch_id": job["batch_id"]},
            ToolContext(workspace=tmp_path),
        )
        return job, status

    job, status = asyncio.run(_run())
    public_job = batch_service.get_status(job["batch_id"])

    assert not status.is_error
    assert "Duplicate items:" in status.output
    assert "https://example.com/existing" in status.output
    assert "by source_url" in status.output
    assert public_job is not None
    assert public_job["items"][0]["duplicate_reason"] == "source_url"


@pytest.mark.asyncio
async def test_silent_batch_completes_and_remains_queryable_after_restart(tmp_path):
    source = tmp_path / "silent.md"
    source.write_text("# Silent import\n\nA complete source.")
    papers = PaperStore(tmp_path)
    deliveries = []
    service = PaperBatchIngestService(workspace=tmp_path, paper_store=papers, rag_client=None,
                                     completion_callback=deliveries.append)
    ctx = ToolContext(workspace=tmp_path, channel="webui", session_key="webui:silent")
    tool = PaperIngestTool(papers, batch_service=service)
    queued = await tool.execute({"sources": [{"source_path": str(source)}], "notify_on_completion": False}, ctx)
    assert not queued.is_error and "Silent" in queued.output
    batch_id = queued.output.split("Batch ID: ", 1)[1].split(".", 1)[0]
    await service.run_batch(batch_id)
    restarted = PaperBatchIngestService(workspace=tmp_path, paper_store=papers, rag_client=None,
                                       completion_callback=deliveries.append)
    await restarted.run_batch(batch_id)
    status = await PaperBatchStatusTool(papers, batch_service=restarted).execute({"batch_id": batch_id}, ctx)
    assert "imported=1" in status.output and papers.count() == 1
    assert restarted.store.get(batch_id)["origin"]["notify_on_completion"] is False
    assert not deliveries
