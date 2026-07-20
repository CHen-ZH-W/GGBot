# GGBot

GGBot is a local-first research agent runtime with a WebUI. It is built for
paper-library work, local RAG, research monitoring, and longer Deep Research
workflows.

The package and command name are lowercase `ggbot`; the project name is GGBot.
The current user-facing entry point is the WebUI:

```bash
ggbot
```

Open `http://127.0.0.1:8080`.

## Screenshots

![GGBot WebUI walkthrough](docs/images/webui-demo.gif)

<details>
<summary>Static screenshots</summary>

![GGBot chat workbench](docs/images/webui-chat.png)

![GGBot paper library](docs/images/webui-papers.png)

![GGBot research watcher](docs/images/webui-watcher.png)

![GGBot Deep Research workflows](docs/images/webui-workflows.png)

</details>

## What Works

- **Chat workbench**: streamed responses, sessions, file uploads, goals, skills,
  MCP tools, and local tool execution.
- **Paper library**: import PDF/Markdown papers, organize collections, edit
  metadata, read extracted content, write notes, and track reading status.
- **Local paper RAG**: index imported papers, preserve source/citation metadata,
  search by collection, inspect index status, and reindex documents.
- **Hybrid retrieval**: BM25 + dense embeddings + RRF fusion in the embedded RAG
  store, with a lightweight offline embedding option and optional BGE-M3/Chroma
  support through the `rag` extra.
- **PDF and multimodal ingest**: pypdf is included by default; the `pdf` extra
  adds MarkItDown/PyMuPDF for richer PDF parsing and optional image extraction.
- **Research Watcher**: create scheduled monitor tasks, run background checks,
  deduplicate findings, optionally ingest matches, and generate daily/weekly/monthly
  reports.
- **Deep Research workflows**: create literature-review, idea-generation, or
  experiment-design runs over a paper collection, with DAG tasks, claim/evidence
  verification, report drafting, and memory writeback.
- **Research memory**: keep research profile, long-term memory, paper/RAG
  knowledge, and shared evidence records as separate storage layers.

## Quick Start

Install from source:

```bash
pip install -e .
```

Set an LLM provider key:

```bash
export OPENAI_API_KEY="sk-..."
```

Start the WebUI:

```bash
ggbot
```

Useful variants:

```bash
ggbot --host 0.0.0.0 --port 8080
ggbot --token local-secret
ggbot --config ~/.ggbot/config.json
```

## Optional Extras

For local vector RAG and stronger PDF parsing:

```bash
pip install -e ".[rag,pdf]"
```

Extras are intentionally split:

- `rag`: `sentence-transformers` and `chromadb`
- `pdf`: `markitdown` and `PyMuPDF`

## Key Commands

```bash
ggbot                         # start WebUI + local API
ggbot --host 0.0.0.0 --port 8080
ggbot --init-config           # write ~/.ggbot/config.json
ggbot --print-config          # print effective config with secrets redacted
ggbot --version
```

The same WebUI process also serves the local HTTP/WebSocket API used by the app,
including OpenAI-compatible `/v1/chat/completions`.

## Workspace

By default, GGBot stores local state under:

```text
~/.ggbot/workspace
```

The important runtime data lives under `research/`:

- `papers/`: paper metadata, collections, and managed files
- `rag/`: local RAG documents, chunks, vectors, and extracted artifacts
- `watcher/`: monitor tasks, daily tasks, runs, and reports
- `workflows/deepresearch/`: Deep Research runs and artifacts
- `memory/` and `evidence/`: long-term research memory and shared evidence

## Runtime Shape

GGBot keeps research features inside the same local agent runtime:

```text
WebUI / HTTP API
  -> HTTPChannel
  -> Gateway + MessageBus
  -> AgentLoop
  -> ContextBuilder
  -> Provider
  -> ToolRegistry
  -> Session / Research stores
```

At startup, `register_research_runtime()` mounts paper tools, watcher tools,
research-memory tools, the RAG client, and Deep Research workflow tools onto the
shared runtime.
